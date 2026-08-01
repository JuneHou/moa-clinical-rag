#!/usr/bin/env python3
"""
Threshold / ROC-curve sweep over the saved per-patient risk scores.

Camera-ready response to two reviewer points:
  R3-W1(c) "no comparison against sweeping the threshold on the single large
           model's ROC curve to match the pipeline's sensitivity"
  R4-W1(a) "the improvement could be from operating point change instead of
           role specialization"

The paper reports each system at one fixed cutoff (p >= 0.5). Those points sit at
different levels of caution, so they cannot separate "ranks patients better" from
"is less cautious". This script recomputes every system across every achievable
cutoff, so the comparison can be made at matched behaviour instead.

Read-only over DAIH/results/. Aggregate metrics only (PHI rule) -- no patient text
is read or written.

Usage:
    python DAIH/experiments/analysis/threshold_sweep.py            # all 4 cells
    python DAIH/experiments/analysis/threshold_sweep.py --cells mortality:mimic4
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _results_io import load_arrays, results_dir  # noqa: E402

OUT_DIR = Path(os.environ.get('MOA_TABLES_DIR',
                              Path(__file__).resolve().parents[2] / 'tables'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# System label -> results dir template. Verified against the submitted .tex:
# every one of these reproduces its published row exactly at the stored predictions.
SYSTEMS = {
    'oss CoT':  'condition_H_bare_oss_{t}_{ds}',        # tab:ablate  oss / single / -- / --
    'qwen CoT': 'condition_H_bare_qwen_{t}_{ds}',       # tab:ablate  Qwen / single / -- / --
    "A'":       'condition_A_oss_{t}_{ds}',             # tab:ablate  oss / multi / v / v  == tab:main oss/oss/oss
    "D'":       'condition_D_oss_qwen_int_{t}_{ds}',    # tab:main    oss/oss/qwen  (ours)
}

CELLS = [('mortality', 'mimic4'), ('mortality', 'mimic3'),
         ('readmission', 'mimic4'), ('readmission', 'mimic3')]

EXP_N = {('mortality', 'mimic3'): 996, ('mortality', 'mimic4'): 987,
         ('readmission', 'mimic3'): 996, ('readmission', 'mimic4'): 1013}

# Published values at cutoff 0.5, MIMIC-IV mortality (Acc, macro-F1, Sens, Spec).
# D' Spec is computed, not published -- D' has no row in tab:ablate, and the 66.9
# that circulates belongs to qwen/qwen/qwen.
PUBLISHED_M4 = {
    'oss CoT':  (77.9, 58.3, 24.2, 90.7),
    'qwen CoT': (68.6, 57.9, 47.4, 73.7),
    "A'":       (78.7, 54.4, 14.7, 94.0),
    "D'":       (66.4, 58.8, 61.1, 67.6),
}

SENS_TARGETS = [50.0, 60.0, 70.0, 80.0]
PAUC_MIN_SENS = 0.5   # high-sensitivity region for the partial AUROC


# ------------------------------------------------------------------ loading

def load_cell(tmpl, task, ds):
    """Return (y, p, stored_pred, fallback_mask) for one condition x cell."""
    y, p, pred = load_arrays(tmpl.format(t=task, ds=ds))
    # Parse-failure rows: the runners store prediction = 1 - label with the score
    # pinned to 0.0/1.0, i.e. at the extreme END on the WRONG side of the label.
    # They are immune to any cutoff change and distort both tails of the curve.
    fallback = ((p == 0.0) | (p == 1.0)) & (pred == 1 - y)
    return y, p, pred, fallback


# ------------------------------------------------------------------ metrics

def metrics_at(y, p, tau):
    """All threshold metrics at `predict positive if p > tau`.

    Strict `>` is the paper's convention (Methods: y_hat = 1[p_hat > 0.5]). It
    matters: one qwen-CoT patient on mort/mimic4 scores exactly 0.50 and is stored
    negative, so `>=` would not reproduce the published row.
    """
    pred = (p > tau).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    n = len(y)
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1p = 2 * ppv * sens / (ppv + sens) if ppv + sens else 0.0
    f1n = 2 * npv * spec / (npv + spec) if npv + spec else 0.0
    return dict(tau=tau, acc=100 * (tp + tn) / n, macro_f1=100 * (f1p + f1n) / 2,
                sens=100 * sens, spec=100 * spec, ppv=100 * ppv,
                flag_rate=100 * (tp + fp) / n, tp=tp, fp=fp, fn=fn, tn=tn, n=n)


def auc_mw(y, p):
    """Tie-corrected Mann-Whitney AUROC -- the same estimator used for the
    published numbers (_analysis_common.auc), so figures agree with the paper."""
    y = np.asarray(y); s = np.asarray(p)
    o = np.argsort(s, kind='mergesort'); sr = s[o]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j < len(s) and sr[j] == sr[i]:
            j += 1
        ranks[i:j] = (i + j - 1) / 2 + 1
        i = j
    r = np.empty(len(s)); r[o] = ranks
    pos = (y == 1); npos = int(pos.sum()); nneg = int((~pos).sum())
    if not npos or not nneg:
        return float('nan')
    return float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def roc_points(y, p):
    """ROC as (fpr, tpr) arrays, from (0,0) to (1,1), tie-aware."""
    order = np.argsort(-p, kind='mergesort')
    ys = y[order]; ps = p[order]
    P = int((y == 1).sum()); N = int((y == 0).sum())
    tps = np.cumsum(ys == 1); fps = np.cumsum(ys == 0)
    # keep only the last index of each run of tied scores
    keep = np.r_[np.diff(ps) != 0, True]
    tpr = np.r_[0.0, tps[keep] / P]
    fpr = np.r_[0.0, fps[keep] / N]
    return fpr, tpr


_TRAPZ = getattr(np, 'trapezoid', None) or np.trapz


def partial_auc(y, p, min_sens=PAUC_MIN_SENS):
    """AUROC restricted to the high-sensitivity region TPR >= min_sens, with
    McClish standardisation so it reads on the same scale as an ordinary AUROC
    (0.5 = chance within that region, 1.0 = perfect).

    Area is integrated over TPR rather than FPR because the region of clinical
    interest is defined by how many deaths are caught, not by the false-alarm rate.
    """
    fpr, tpr = roc_points(y, p)
    if tpr[-1] < min_sens:
        return float('nan')
    f_at = np.interp(min_sens, tpr, fpr)          # curve at exactly TPR = min_sens
    mask = tpr >= min_sens
    t = np.r_[min_sens, tpr[mask]]
    f = np.r_[f_at, fpr[mask]]
    area = float(_TRAPZ(1 - f, t))                # between the curve and FPR = 1
    m = min_sens
    a_max = 1.0 - m                               # perfect: FPR = 0 throughout
    a_min = 0.5 - m + m * m / 2                   # chance: FPR = TPR
    return 0.5 * (1 + (area - a_min) / (a_max - a_min))


# ------------------------------------------------------------------ sweep

def sweep(y, p):
    """Metrics at every achievable cutoff. Scores are coarse (~55 distinct values
    with heavy ties), so the curve is built on the sorted unique scores rather
    than an arbitrary fixed grid."""
    taus = np.unique(p)
    # with strict `>`, tau = max score flags nobody; prepend a cutoff below the
    # minimum so the "flag everyone" end of the curve is reachable too
    taus = np.r_[taus[0] - 1e-9, taus]
    return [metrics_at(y, p, float(t)) for t in taus]


def at_matched_sens(rows, target):
    """Most conservative cutoff (largest tau) that still reaches `target`
    sensitivity. Sensitivity is monotone non-increasing in tau, so this is the
    best specificity available at that sensitivity."""
    ok = [r for r in rows if r['sens'] >= target - 1e-9]
    return max(ok, key=lambda r: r['tau']) if ok else None


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='*', default=None,
                    help='e.g. mortality:mimic4 (default: all four)')
    ap.add_argument('--out_prefix', default='threshold_sweep')
    args = ap.parse_args()

    cells = CELLS
    if args.cells:
        want = {tuple(c.split(':')) for c in args.cells}
        cells = [c for c in CELLS if c in want]

    all_rows = []       # long-format records for the CSV
    summary = {}        # (cell, system) -> dict

    for task, ds in cells:
        for label, tmpl in SYSTEMS.items():
            y, p, stored, fallback = load_cell(tmpl, task, ds)

            # --- assertions: these dirs must be the ones behind the final tables
            assert len(y) == EXP_N[(task, ds)], \
                f'{label} {task}/{ds}: n={len(y)} expected {EXP_N[(task, ds)]}'
            m05 = metrics_at(y, p, 0.5)
            disagree = int((stored != (p > 0.5).astype(int)).sum())
            assert disagree <= 2, \
                f'{label} {task}/{ds}: {disagree} stored predictions differ from p>0.5'

            rows = sweep(y, p)
            full_auc = auc_mw(y, p)
            p_auc = partial_auc(y, p)

            summary[(task, ds, label)] = dict(
                at05=m05, auc=full_auc, pauc=p_auc, n=len(y),
                n_fallback=int(fallback.sum()), n_distinct=len(np.unique(p)),
                prev=100 * float((y == 1).mean()), rows=rows,
                # same curve with parse-failure rows dropped (robustness column)
                auc_nofb=auc_mw(y[~fallback], p[~fallback]),
                pauc_nofb=partial_auc(y[~fallback], p[~fallback]),
                rows_nofb=sweep(y[~fallback], p[~fallback]),
            )
            for r in rows:
                all_rows.append(dict(task=task, dataset=ds, system=label, **r))

    # ---- verify the published cutoff-0.5 numbers on MIMIC-IV mortality
    print('=' * 78)
    print('CHECK: cutoff 0.5 vs published (MIMIC-IV mortality)')
    print(f"{'system':10} {'Acc':>13} {'macroF1':>13} {'Sens':>13} {'Spec':>13}")
    bad = 0
    for label in SYSTEMS:
        k = ('mortality', 'mimic4', label)
        if k not in summary:
            continue
        m = summary[k]['at05']
        pub = PUBLISHED_M4[label]
        got = (m['acc'], m['macro_f1'], m['sens'], m['spec'])
        flag = ''
        for g, q in zip(got, pub):
            if abs(g - q) > 0.15:
                flag = '  <<< MISMATCH'; bad += 1
        print(f"{label:10} " + ' '.join(f'{q:6.1f}/{g:6.1f}' for q, g in zip(pub, got)) + flag)
    print(f'({bad} mismatches; pub/computed)')

    # ---- headline: matched-sensitivity comparison
    lines = []
    lines.append('# Threshold / ROC sweep — matched-behaviour comparison\n')
    lines.append('Generated by `DAIH/experiments/analysis/threshold_sweep.py` '
                 '(read-only over saved per-patient risk scores; no runs re-executed).\n')
    lines.append("`predict positive if p > tau` (the paper's convention). Curves are built on "
                 "each system's achievable cutoffs (its sorted unique scores), not a fixed grid, "
                 'because the scores are coarse and heavily tied.\n')

    for task, ds in cells:
        prev = summary[(task, ds, "D'")]['prev']
        lines.append(f'\n## {task} · {ds}  (n={EXP_N[(task, ds)]}, positives {prev:.1f}%)\n')
        lines.append('### Where each system sits at the default cutoff 0.5\n')
        lines.append('| system | tau | Acc | macro-F1 | Sens | Spec | flagged % | AUROC | pAUC(Sens>=.5) | ties | fallback rows |')
        lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for label in SYSTEMS:
            s = summary[(task, ds, label)]; m = s['at05']
            lines.append(f"| {label} | 0.50 | {m['acc']:.1f} | {m['macro_f1']:.1f} | "
                         f"{m['sens']:.1f} | {m['spec']:.1f} | {m['flag_rate']:.1f} | "
                         f"{s['auc']:.3f} | {s['pauc']:.3f} | {s['n_distinct']} | {s['n_fallback']} |")

        # NB: use D''s exact sensitivity, not a rounded copy -- rounding 61.0526 up
        # to 61.1 makes D''s own default cutoff fail its own target.
        dprime_sens = summary[(task, ds, "D'")]['at05']['sens']
        cand = sorted(SENS_TARGETS + [dprime_sens], key=lambda v: (round(v, 1), v))
        seen = set()
        targets = []
        for t in cand:
            if round(t, 1) not in seen:
                seen.add(round(t, 1))
                targets.append(t)
        lines.append(f"\n### Specificity at matched sensitivity "
                     f"(D' reaches {dprime_sens:.1f} at its default cutoff)\n")
        lines.append('| target Sens | system | tau | achieved Sens | Spec | macro-F1 | flagged % |')
        lines.append('|---|---|---|---|---|---|---|')
        for tgt in targets:
            for label in SYSTEMS:
                r = at_matched_sens(summary[(task, ds, label)]['rows'], tgt)
                mark = " **(D' default)**" if (label == "D'" and abs(tgt - dprime_sens) < 0.05) else ''
                if r is None:
                    lines.append(f'| {tgt:.1f} | {label} | — | unreachable | — | — | — |')
                else:
                    lines.append(f"| {tgt:.1f} | {label}{mark} | {r['tau']:.2f} | {r['sens']:.1f} | "
                                 f"{r['spec']:.1f} | {r['macro_f1']:.1f} | {r['flag_rate']:.1f} |")

        lines.append('\n### Robustness — parse-failure rows excluded\n')
        lines.append('| system | rows dropped | AUROC | pAUC(Sens>=.5) |')
        lines.append('|---|---|---|---|')
        for label in SYSTEMS:
            s = summary[(task, ds, label)]
            lines.append(f"| {label} | {s['n_fallback']} | {s['auc_nofb']:.3f} | {s['pauc_nofb']:.3f} |")

    md = '\n'.join(lines) + '\n'
    (OUT_DIR / f'{args.out_prefix}.md').write_text(md)

    # ---- full per-cutoff CSV
    import csv
    csv_path = OUT_DIR / f'{args.out_prefix}_full.csv'
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    print(f'\nWrote {OUT_DIR / (args.out_prefix + ".md")}')
    print(f'Wrote {csv_path}  ({len(all_rows)} rows)')

    # ---- console headline
    print('\n' + '=' * 78)
    for task, ds in cells:
        d = summary[(task, ds, "D'")]
        tgt = d['at05']['sens']
        print(f'\n{task}·{ds} — matched to D\' Sens {tgt:.1f}:')
        for label in SYSTEMS:
            r = at_matched_sens(summary[(task, ds, label)]['rows'], tgt)
            s = summary[(task, ds, label)]
            if r is None:
                print(f'  {label:10} unreachable')
            else:
                print(f"  {label:10} tau={r['tau']:.2f}  Sens {r['sens']:5.1f}  "
                      f"Spec {r['spec']:5.1f}  macroF1 {r['macro_f1']:5.1f}   "
                      f"[AUROC {s['auc']:.3f}  pAUC {s['pauc']:.3f}]")

    return summary


if __name__ == '__main__':
    main()
