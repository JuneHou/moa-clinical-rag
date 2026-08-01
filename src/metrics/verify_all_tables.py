#!/usr/bin/env python3
"""
Map every row of every table in the submitted paper to the results directory that
produced it, and verify the numbers still reproduce from the logs.

Purpose: this is the gate before pruning DAIH/results/. A directory is kept only if
it reproduces a printed number; anything unreferenced is provably safe to drop.

Aggregate metrics only (PHI rule). Read-only.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _results_io import available_conditions, load_arrays  # noqa: E402
CELLS = [('IV-Mort', 'mortality', 'mimic4'), ('III-Mort', 'mortality', 'mimic3'),
         ('IV-Read', 'readmission', 'mimic4'), ('III-Read', 'readmission', 'mimic3')]

# ---------------------------------------------------------------- row -> dir mapping
# tab:ablate rows, as (model, Topo, RAG, Sim) -> dir template
ABLATE = {
    ('oss',  'single', '--', '--'): 'condition_H_bare_oss_{t}_{ds}',
    ('oss',  'single', 'v',  'v'):  'condition_single_oss_sim_rag_or_{t}_{ds}',
    ('oss',  'single', 'v',  '--'): 'condition_single_oss_rag_nosim_{t}_{ds}',
    ('oss',  'multi',  '--', 'v'):  'condition_A_oss_norag_{t}_{ds}',
    ('oss',  'multi',  'v',  'v'):  'condition_A_oss_{t}_{ds}',
    ('Qwen', 'single', '--', '--'): 'condition_H_bare_qwen_{t}_{ds}',
    ('Qwen', 'single', 'v',  'v'):  'condition_single_qwen_sim_rag_{t}_{ds}',
    ('Qwen', 'single', 'v',  '--'): 'condition_single_qwen_rag_nosim_{t}_{ds}',
    ('Qwen', 'multi',  '--', 'v'):  'condition_qwen_multi_norag_{t}_{ds}',
    ('Qwen', 'multi',  'v',  'v'):  'condition_qwen_multi_sim_rag_{t}_{ds}',
}
# tab:main extra row not in ablate
MAIN_EXTRA = {'oss/oss/qwen (D)': 'condition_D_oss_qwen_int_{t}_{ds}'}

# Published tab:ablate values: (Acc, F1, Sens, Spec) per cell, column order
# MIMIC-IV Mort | MIMIC-III Mort | MIMIC-IV Read | MIMIC-III Read
ABLATE_TEX = {
    ('oss', 'single', '--', '--'): [(77.9, 58.3, 24.2, 90.7), (70.6, 48.4, 46.3, 72.0),
                                    (49.0, 45.2, 24.6, 70.1), (43.3, 35.0, 7.0, 87.3)],
    ('oss', 'single', 'v', 'v'):   [(71.6, 52.8, 22.1, 83.4), (61.2, 42.0, 33.3, 62.8),
                                    (47.7, 47.7, 48.8, 46.7), (43.8, 43.1, 49.6, 36.7)],
    ('oss', 'single', 'v', '--'):  [(48.5, 37.7, 17.9, 55.8), (59.7, 42.0, 40.7, 60.8),
                                    (49.1, 49.0, 56.5, 42.6), (51.9, 46.6, 76.2, 22.4)],
    ('oss', 'multi', '--', 'v'):   [(78.3, 51.3, 10.0, 94.6), (80.0, 50.5, 25.9, 83.1),
                                    (50.1, 48.9, 37.4, 61.3), (47.5, 46.9, 33.9, 64.0)],
    ('oss', 'multi', 'v', 'v'):    [(78.7, 54.4, 14.7, 94.0), (74.4, 46.9, 22.2, 77.4),
                                    (47.5, 47.2, 43.5, 50.9), (48.8, 48.8, 42.1, 56.9)],
    ('Qwen', 'single', '--', '--'):[(68.6, 57.9, 47.4, 73.7), (50.6, 39.7, 74.1, 49.3),
                                    (48.6, 42.7, 86.6, 15.5), (53.3, 37.5, 94.5, 3.3)],
    ('Qwen', 'single', 'v', 'v'):  [(37.4, 37.4, 94.7, 23.7), (11.4, 11.4, 98.1, 6.5),
                                    (46.8, 34.3, 97.2, 3.0), (54.6, 35.5, 99.5, 0.2)],
    ('Qwen', 'single', 'v', '--'): [(33.0, 32.9, 96.8, 17.8), (10.5, 10.5, 100.0, 5.4),
                                    (47.0, 36.0, 95.1, 5.2), (54.9, 36.4, 99.3, 1.1)],
    ('Qwen', 'multi', '--', 'v'):  [(68.1, 58.8, 53.7, 71.5), (42.6, 34.2, 63.0, 41.4),
                                    (48.2, 40.3, 90.9, 11.1), (53.5, 40.6, 91.4, 7.6)],
    ('Qwen', 'multi', 'v', 'v'):   [(65.6, 58.0, 60.0, 66.9), (40.0, 33.0, 72.2, 38.1),
                                    (49.9, 41.0, 95.3, 10.3), (54.8, 39.4, 96.0, 4.9)],
}
D_TEX = [(66.4, 58.8, 61.1), (36.4, 30.2, 59.3), (46.1, 34.7, 94.5), (53.4, 36.2, 96.2)]

# tab:auroc published AUROC (%) per cell, in tex column order m3, m4, rd3, rd4 -> reorder below
AUROC_TEX = {   # keyed by ablate row, values in CELLS order (IV-Mort, III-Mort, IV-Read, III-Read)
    ('oss', 'single', '--', '--'): (76.3, 63.5, 43.1, 42.2),
    ('oss', 'single', 'v', 'v'):   (63.8, 48.4, 45.7, 40.6),
    ('oss', 'multi', '--', 'v'):   (74.1, 57.8, 49.7, 48.5),
    ('oss', 'multi', 'v', 'v'):    (73.0, 53.3, 45.4, 48.5),
    ('Qwen', 'single', '--', '--'):(66.6, 62.5, 54.2, 49.8),
    ('Qwen', 'single', 'v', 'v'):  (61.5, 52.5, 52.0, 49.9),
    ('Qwen', 'multi', '--', 'v'):  (69.3, 52.1, 51.8, 50.4),
    ('Qwen', 'multi', 'v', 'v'):   (67.7, 59.7, 55.1, 52.8),
}


def load(d):
    y, p, pred = load_arrays(d)
    return y, pred, p


def metrics(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    n = len(y)
    sens = tp / (tp + fn) if tp + fn else 0
    spec = tn / (tn + fp) if tn + fp else 0
    pp = tp / (tp + fp) if tp + fp else 0
    pn = tn / (tn + fn) if tn + fn else 0
    f1p = 2 * pp * sens / (pp + sens) if pp + sens else 0
    f1n = 2 * pn * spec / (pn + spec) if pn + spec else 0
    return (100 * (tp + tn) / n, 100 * (f1p + f1n) / 2, 100 * sens, 100 * spec)


def auc(y, s):
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    o = np.argsort(s, kind='mergesort'); sr = s[o]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j < len(s) and sr[j] == sr[i]:
            j += 1
        ranks[i:j] = (i + j - 1) / 2 + 1; i = j
    r = np.empty(len(s)); r[o] = ranks
    pos = y == 1; npos, nneg = int(pos.sum()), int((~pos).sum())
    return float('nan') if not npos or not nneg else 100 * (r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main():
    used, bad = set(), 0
    TOL = 0.6
    print('=' * 100)
    print('tab:ablate + tab:main + tab:auroc  (tex / computed, flagged if |diff| > 0.6)')
    print('=' * 100)
    for row, tmpl in ABLATE.items():
        for ci, (cname, t, ds) in enumerate(CELLS):
            d = tmpl.format(t=t, ds=ds)
            try:
                y, pred, p = load(d)
            except Exception as e:
                print(f'{row} {cname}: LOAD FAIL {d} {e}'); bad += 1; continue
            if len(y) == 0:
                print(f'{row} {cname}: EMPTY {d}'); bad += 1; continue
            used.add(d)
            got = metrics(y, pred)
            exp = ABLATE_TEX[row][ci]
            flags = [n for n, g, e in zip('Acc F1 Sens Spec'.split(), got, exp) if abs(g - e) > TOL]
            if row in AUROC_TEX:
                ga, ea = auc(y, p), AUROC_TEX[row][ci]
                if not np.isnan(ga) and abs(ga - ea) > TOL:
                    flags.append('AUROC')
            if flags:
                bad += 1
                print(f'  MISMATCH {row} {cname} [{d}] {flags}')
                print(f'      tex {exp}  computed {tuple(round(x,1) for x in got)}')
    # D' row (tab:main only, Acc/F1/Sens)
    for ci, (cname, t, ds) in enumerate(CELLS):
        d = MAIN_EXTRA['oss/oss/qwen (D)'].format(t=t, ds=ds)
        y, pred, p = load(d); used.add(d)
        got = metrics(y, pred)[:3]; exp = D_TEX[ci]
        flags = [n for n, g, e in zip('Acc F1 Sens'.split(), got, exp) if abs(g - e) > TOL]
        if flags:
            bad += 1
            print(f"  MISMATCH D' {cname} [{d}] {flags}  tex {exp} computed {tuple(round(x,1) for x in got)}")

    print(f'\n{bad} mismatching row-cells.')
    print(f'{len(used)} directories are referenced by the full-set tables.')

    unref = sorted(set(available_conditions()) - used)
    print(f'\n{len(unref)} directories NOT referenced by these tables '
          f'(n=100 factorial dirs are expected here and are checked separately):')
    for d in unref:
        print(f'    {d}')
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
