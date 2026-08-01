#!/usr/bin/env python3
"""
Deep-dive on the signal-location hypothesis: is "the outcome is/ isn't recoverable
from the index-admission features" THE factor that governs the module reactions?

Three probes, all on the SAME features the LLM sees (conditions+procedures+drugs):
  S1  ceiling robustness  : CV AUROC under logistic AND HistGradientBoosting AND a
                            majority/most-frequent-code baseline -- does the
                            readmission ceiling survive a strong nonlinear model?
  S2  where the signal is : univariate AUROC of each case-complexity / disease-flag
                            covariate vs the label, per task (which features carry it).
  S3  influential-factor  : line up per-cell intrinsic signal (best feature AUROC,
                            LLM bare AUROC) against per-cell module benefit and
                            report Spearman -- does signal strength predict benefit?

Aggregate metrics only; no codes / no patient text. No network / API.
"""
from __future__ import annotations
import sys, json
import numpy as np
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_baseline as FB
import _analysis_common as C

CELLS = [('mortality', 'mimic3'), ('mortality', 'mimic4'),
         ('readmission', 'mimic3'), ('readmission', 'mimic4')]


# ---- S1: ceiling robustness under stronger models -------------------------
def cv_models(task, ds, folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    bags, y = FB.load_cell(task, ds)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    res = {'logreg': [], 'hgb': []}
    for tr, te in skf.split(np.zeros(len(y)), y):
        Xtr, vocab = FB.design_matrix([bags[i] for i in tr], min_df=5)
        Xte, _ = FB.design_matrix([bags[i] for i in te], vocab=vocab)
        lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Xtr, y[tr])
        res['logreg'].append(roc_auc_score(y[te], lr.predict_proba(Xte)[:, 1]))
        hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             max_depth=4).fit(Xtr, y[tr])
        res['hgb'].append(roc_auc_score(y[te], hgb.predict_proba(Xte)[:, 1]))
    return {k: (np.mean(v), np.std(v)) for k, v in res.items()}


# ---- S2: univariate covariate signal --------------------------------------
def covariate_signal(task, ds):
    recs = json.load(open(FB.EHR / f'{ds}_{task}_samples_test.json'))
    y = np.array([int(r['label']) for r in recs])
    rows = []
    for r in recs:
        c = {'n_cond': len(FB._flatten(r.get('conditions'))),
             'n_proc': len(FB._flatten(r.get('procedures'))),
             'n_drug': len(FB._flatten(r.get('drugs')))}
        rows.append(c)
    keys = ['n_cond', 'n_proc', 'n_drug']
    out = {}
    for k in keys:
        x = np.array([r[k] for r in rows], dtype=float)
        out[k] = C.auc(y, x)   # AUROC of the single covariate as a score
    return out, int(y.sum()), len(y)


def main():
    print("== S1: feature-only ceiling under logistic vs HistGBM (CV AUROC) ==")
    print(f"{'cell':20} {'pos%':>5} {'logreg':>14} {'HistGBM':>14}")
    feat_auc = {}
    for t, ds in CELLS:
        m = cv_models(t, ds)
        feat_auc[(t, ds)] = max(m['logreg'][0], m['hgb'][0])
        bags, y = FB.load_cell(t, ds)
        print(f"{t+' '+ds:20} {100*y.mean():>5.1f} "
              f"{m['logreg'][0]:.3f}+/-{m['logreg'][1]:.3f} "
              f"{m['hgb'][0]:.3f}+/-{m['hgb'][1]:.3f}")

    print("\n== S2: univariate AUROC of case-complexity covariates vs label ==")
    print(f"{'cell':20} {'n_cond':>7} {'n_proc':>7} {'n_drug':>7}")
    for t, ds in CELLS:
        cs, pos, n = covariate_signal(t, ds)
        print(f"{t+' '+ds:20} {cs['n_cond']:7.3f} {cs['n_proc']:7.3f} {cs['n_drug']:7.3f}")
    print("  (AUROC>.5 => more codes -> higher event prob; ~.5 => no monotone signal)")

    print("\n== S3: does per-cell intrinsic signal predict module benefit? (pooled oss+qwen, n=8) ==")
    # intrinsic signal: feature-only best AUROC (shared) + LLM bare AUROC (per model, backbone)
    bare = {('oss','mortality','mimic3'):.635,('oss','mortality','mimic4'):.763,
            ('oss','readmission','mimic3'):.422,('oss','readmission','mimic4'):.431,
            ('qwen','mortality','mimic3'):.625,('qwen','mortality','mimic4'):.666,
            ('qwen','readmission','mimic3'):.498,('qwen','readmission','mimic4'):.542}
    # debate benefit = multi-single accuracy gap ; similars benefit = single_nosim->single dAUROC
    debate = {('oss','mortality','mimic3'):.13,('oss','mortality','mimic4'):.09,
              ('oss','readmission','mimic3'):.05,('oss','readmission','mimic4'):-.00,
              ('qwen','mortality','mimic3'):.29,('qwen','mortality','mimic4'):.28,
              ('qwen','readmission','mimic3'):.00,('qwen','readmission','mimic4'):.03}
    sim = {('oss','mortality','mimic3'):.009,('oss','mortality','mimic4'):.225,
           ('oss','readmission','mimic3'):-.090,('oss','readmission','mimic4'):-.029,
           ('qwen','mortality','mimic3'):-.073,('qwen','mortality','mimic4'):-.021,
           ('qwen','readmission','mimic3'):.014,('qwen','readmission','mimic4'):.007}
    print(f"{'model cell':26} {'featAUC':>7} {'bareAUC':>7} {'debateGap':>9} {'simdAUC':>8}")
    fa, ba, dg, sd = [], [], [], []
    for m in ['oss','qwen']:
        for t, ds in CELLS:
            print(f"{m+' '+t+' '+ds:26} {feat_auc[(t,ds)]:7.3f} {bare[(m,t,ds)]:7.3f} "
                  f"{debate[(m,t,ds)]:9.2f} {sim[(m,t,ds)]:8.3f}")
            fa.append(feat_auc[(t,ds)]); ba.append(bare[(m,t,ds)])
            dg.append(debate[(m,t,ds)]); sd.append(sim[(m,t,ds)])
    from scipy.stats import spearmanr
    for name,sig in [('featAUC',fa),('bareAUC',ba)]:
        for bname,ben in [('debateGap',dg),('simdAUC',sd)]:
            r,p = spearmanr(sig,ben)
            print(f"  Spearman({name}, {bname}) = {r:+.2f}  (p={p:.2f}, n=8)")


if __name__ == '__main__':
    main()
