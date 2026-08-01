#!/usr/bin/env python3
"""
Backbone table for the task-asymmetry mechanism investigation.

Per (model, task, dataset, stage) computes, from the existing per-sample logs:
  AUROC, Tjur's D (signed discrimination slope), accuracy, positive-class F1,
  sensitivity, specificity, mean predicted prob (operating point).
Then the RAG-marginal transitions on shared samples:
  bare -> single_nosim  (pure RAG effect, single agent)
  single_nosim -> single (pure similars effect = E1)
  mnorag -> multi        (pure RAG effect, multi agent)
reporting dAUROC, dTjur, and fixes (wrong->right) / breaks (right->wrong).

Reuses DAIH/experiments/analysis/_analysis_common.{load,auc}. Aggregate metrics
only; no patient text. No network / API.
"""
from __future__ import annotations
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _analysis_common as C

CELLS = [('mortality', 'mimic3'), ('mortality', 'mimic4'),
         ('readmission', 'mimic3'), ('readmission', 'mimic4')]
MODELS = ['oss', 'qwen']

# extra stage: single + RAG, NO similars (the E1 zero-shot arm)
COND_NOSIM = {'oss': 'condition_single_oss_rag_nosim_{t}_{ds}',
              'qwen': 'condition_single_qwen_rag_nosim_{t}_{ds}'}
STAGES = ['bare', 'single_nosim', 'single', 'mnorag', 'multi']


def _load(stage, m, t, ds):
    if stage == 'single_nosim':
        import glob, json
        d = f"{C.RES}/{COND_NOSIM[m].format(t=t, ds=ds)}/logs"
        fs = glob.glob(d + '/*.json')
        if not fs:
            return None
        out = {}
        for f in fs:
            o = json.load(open(f))
            y, p = o.get('label'), o.get('mortality_probability')
            if y is None or p is None:
                continue
            pr = o.get('prediction')
            out[o['sample_id']] = {'y': int(y), 'p': float(p),
                                   'pred': int(pr) if pr is not None else int(p >= .5)}
            out[o['sample_id']]['correct'] = int(out[o['sample_id']]['pred'] == int(y))
        return out if len(out) >= C.EXP[(t, ds)] * 0.98 else None
    return C.load(stage, m, t, ds)


def _metrics(rec):
    y = np.array([r['y'] for r in rec.values()])
    p = np.array([r['p'] for r in rec.values()])
    pred = np.array([r['pred'] for r in rec.values()])
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    tjur = (p[y == 1].mean() - p[y == 0].mean()) if (y == 1).any() and (y == 0).any() else float('nan')
    return dict(auc=C.auc(y, p), tjur=tjur, acc=(tp + tn) / len(y),
                f1=f1, sens=sens, spec=spec, meanp=float(p.mean()), n=len(y))


def _transition(a, b):
    """fixes = wrong-in-a & right-in-b; breaks = right-in-a & wrong-in-b (shared sids)."""
    sids = set(a) & set(b)
    fixes = sum(1 for s in sids if not a[s]['correct'] and b[s]['correct'])
    breaks = sum(1 for s in sids if a[s]['correct'] and not b[s]['correct'])
    da = C.auc([b[s]['y'] for s in sids], [b[s]['p'] for s in sids]) - \
        C.auc([a[s]['y'] for s in sids], [a[s]['p'] for s in sids])
    return fixes, breaks, da, len(sids)


def main():
    for m in MODELS:
        print(f"\n################ {m.upper()} ################")
        print(f"{'cell':18} {'stage':13} {'AUROC':>6} {'Tjur':>7} {'acc':>5} "
              f"{'F1':>5} {'sens':>5} {'spec':>5} {'meanp':>6}")
        cache = {}
        for t, ds in CELLS:
            for st in STAGES:
                rec = _load(st, m, t, ds)
                cache[(t, ds, st)] = rec
                if rec is None:
                    print(f"{t+' '+ds:18} {st:13} {'--missing--':>6}")
                    continue
                x = _metrics(rec)
                print(f"{t+' '+ds:18} {st:13} {x['auc']:6.3f} {x['tjur']:+7.3f} "
                      f"{x['acc']:5.2f} {x['f1']:5.2f} {x['sens']:5.2f} {x['spec']:5.2f} "
                      f"{x['meanp']:6.3f}")
        print(f"\n  -- RAG/similar marginals ({m}) : fixes / breaks / dAUROC --")
        for t, ds in CELLS:
            for (sa, sb, tag) in [('bare', 'single_nosim', 'RAG(single)'),
                                  ('single_nosim', 'single', 'SIM(single)'),
                                  ('mnorag', 'multi', 'RAG(multi)')]:
                a, b = cache.get((t, ds, sa)), cache.get((t, ds, sb))
                if a and b:
                    fx, bk, da, n = _transition(a, b)
                    print(f"  {t+' '+ds:18} {tag:12} fixes={fx:4d} breaks={bk:4d} "
                          f"net={fx-bk:+4d}  dAUROC={da:+.3f}  (n={n})")


if __name__ == '__main__':
    main()
