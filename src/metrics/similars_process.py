#!/usr/bin/env python3
"""
Decision-process probe for the SIMILAR-PATIENT module (the B2 analog for similars).
NOTHING here references the label or correctness -- it asks how the *decision
process* changes when the contrastive exemplars are added, per task.

For matched samples (same patient) in the nosim (zero-shot) vs sim (few-shot)
single-agent conditions:
  1. decision movement  : mean |p_sim - p_nosim|  -- how much the exemplars move the call
  2. exemplar engagement : token-overlap of the sim-condition reasoning with the
                           positive+negative exemplar contexts (does the agent
                           actually reason about the comparison?)
  3. responsiveness      : corr(engagement, |p_sim - p_nosim|) -- does engaging the
                           comparison move the decision? (process analog of B2)
  4. decision geometry   : std(p) and decisive-fraction (|p-.5|>.3), nosim vs sim
                           -- does the module sharpen or flatten commitment?

Reuses _analysis_common.{manifest,lex}. Aggregate only; no patient text printed.
"""
from __future__ import annotations
import sys, glob, json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _analysis_common as C

CELLS = [('mortality', 'mimic3'), ('mortality', 'mimic4'),
         ('readmission', 'mimic3'), ('readmission', 'mimic4')]
NOSIM = {'oss': 'condition_single_oss_rag_nosim_{t}_{ds}',
         'qwen': 'condition_single_qwen_rag_nosim_{t}_{ds}'}
SIM = {'oss': 'condition_single_oss_sim_rag_or_{t}_{ds}',
       'qwen': 'condition_single_qwen_sim_rag_{t}_{ds}'}


def _load(tmpl, m, t, ds):
    out = {}
    for f in glob.glob(f"{C.RES}/{tmpl[m].format(t=t, ds=ds)}/logs/*.json"):
        o = json.load(open(f))
        p = o.get('mortality_probability')
        if p is None:
            continue
        out[o['sample_id']] = {'p': float(p),
                               'reason': (o.get('single_agent_initial') or '') + ' ' +
                                         (o.get('single_agent_final') or '')}
    return out


def _pearson(x, y):
    x, y = np.array(x), np.array(y)
    if len(x) < 10 or x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def _geom(ps):
    ps = np.array(ps)
    return ps.std(), float(np.mean(np.abs(ps - 0.5) > 0.3))


def main():
    print(f"{'model cell':24} {'|dP|':>6} {'engage':>7} {'r(eng,dP)':>10} "
          f"{'std_no':>7} {'std_si':>7} {'dec_no':>7} {'dec_si':>7}")
    for m in ['oss', 'qwen']:
        for t, ds in CELLS:
            man = C.manifest(t, ds)
            a = _load(NOSIM, m, t, ds); b = _load(SIM, m, t, ds)
            shared = set(a) & set(b) & set(man)
            if len(shared) < 30:
                print(f"{m+' '+t+' '+ds:24} too few shared ({len(shared)})")
                continue
            dP, eng = [], []
            for s in shared:
                dP.append(abs(b[s]['p'] - a[s]['p']))
                exemplar = (man[s]['positive_similars'] or '') + ' ' + (man[s]['negative_similars'] or '')
                e = C.lex(b[s]['reason'], exemplar)
                eng.append(e if e == e else 0.0)
            sno, dno = _geom([a[s]['p'] for s in shared])
            ssi, dsi = _geom([b[s]['p'] for s in shared])
            print(f"{m+' '+t+' '+ds:24} {np.mean(dP):6.3f} {np.mean(eng):7.3f} "
                  f"{_pearson(eng, dP):10.3f} {sno:7.3f} {ssi:7.3f} {dno:7.2f} {dsi:7.2f}")
    print("\n|dP|=mean decision movement when exemplars added; engage=reasoning<->exemplar "
          "token overlap;\nr(eng,dP)=does engaging the comparison move the decision; "
          "std/dec = spread & decisive-fraction (|p-.5|>.3), nosim vs sim.")


if __name__ == '__main__':
    main()
