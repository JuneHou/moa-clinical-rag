"""Reading saved per-sample prediction records.

Records are stored one condition per gzipped JSON-lines file under the results
directory. The legacy layout (one directory of per-sample .json files) is still
accepted so runs produced by the prediction scripts can be read before they are
compacted.

Aggregate use only: callers take labels, scores and counts. Record text fields are
present in the archives but are not part of any released artifact.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
from pathlib import Path

import yaml

_CFG = None


def results_dir() -> Path:
    """Root holding the condition archives. Resolution order:
    MOA_RESULTS_DIR env var, then results_dir in config/paths.yaml, then ./results.
    """
    global _CFG
    if os.environ.get('MOA_RESULTS_DIR'):
        return Path(os.environ['MOA_RESULTS_DIR'])
    if _CFG is None:
        root = Path(__file__).resolve().parents[2]
        for name in ('paths.yaml', 'paths.example.yaml'):
            p = root / 'config' / name
            if p.exists():
                _CFG = yaml.safe_load(p.read_text()) or {}
                break
        else:
            _CFG = {}
    return Path(_CFG.get('results_dir') or Path(__file__).resolve().parents[2] / 'results')


def iter_records(condition: str):
    """Yield each saved record for `condition` as a dict.

    Accepts either <results>/<condition>.jsonl.gz or <results>/<condition>/logs/*.json.
    Raises FileNotFoundError if neither exists.
    """
    base = results_dir()
    archive = base / f'{condition}.jsonl.gz'
    if archive.exists():
        with gzip.open(archive, 'rt') as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
        return
    legacy = base / condition / 'logs'
    files = sorted(glob.glob(str(legacy / '*.json')))
    if not files:
        raise FileNotFoundError(f'no records for condition {condition!r} under {base}')
    for f in files:
        yield json.load(open(f))


def load_arrays(condition: str, strict_threshold: float = 0.5):
    """Return (y, score, stored_pred) as numpy arrays for `condition`.

    The score field is named `mortality_probability` for every task; the name is
    historical and holds P(positive class) for readmission as well. Records missing
    a label or a score are skipped.
    """
    import numpy as np
    y, p, pred = [], [], []
    for o in iter_records(condition):
        yi, pi = o.get('label'), o.get('mortality_probability')
        if yi is None or pi is None:
            continue
        pr = o.get('prediction')
        y.append(int(yi)); p.append(float(pi))
        pred.append(int(pr) if pr is not None else int(float(pi) > strict_threshold))
    return np.array(y), np.array(p), np.array(pred)


def available_conditions():
    base = results_dir()
    out = {p.name[:-len('.jsonl.gz')] for p in base.glob('*.jsonl.gz')}
    out |= {p.parent.name for p in base.glob('*/logs') if p.is_dir()}
    return sorted(out)
