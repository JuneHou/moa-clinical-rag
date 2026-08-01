#!/usr/bin/env python3
"""
H1 deciding test: is the prediction ceiling set by the TASK/DATA or by the LLM?

Fits a plain bag-of-codes logistic regression on the SAME index-admission EHR the
LLM sees (conditions + procedures + drugs, flattened across visits), per task /
dataset, and reports stratified cross-validated AUROC + AUPRC. The mortality and
readmission test sets share identical input features (verified: mimic3 996/996,
mimic4 666 shared, 0 feature diffs) -- only the label differs -- so this isolates
whether each OUTCOME is linearly recoverable from the inputs at all.

Reads only the credentialed sample JSONs; prints aggregate metrics only (no codes,
no patient text). No network, no API.

Usage: python DAIH/experiments/analysis/feature_baseline.py
"""
from __future__ import annotations
import json
import numpy as np
import os
from pathlib import Path

ROOT = Path(os.environ.get("MOA_ROOT") or next(
    p for p in Path(__file__).resolve().parents if (p / "config").is_dir()))
EHR = ROOT / 'KARE' / 'data' / 'ehr_data'
CELLS = [('mortality', 'mimic3'), ('mortality', 'mimic4'),
         ('readmission', 'mimic3'), ('readmission', 'mimic4')]


def _flatten(field):
    """list-of-lists (per visit) -> flat list of code strings."""
    out = []
    for v in field or []:
        if isinstance(v, list):
            out.extend(str(x) for x in v)
        else:
            out.append(str(v))
    return out


def _bag(rec, prefix=True):
    codes = []
    for sec in ('conditions', 'procedures', 'drugs'):
        tag = sec[0] + ':' if prefix else ''
        codes += [tag + c for c in _flatten(rec.get(sec))]
    return set(codes)


def load_cell(task, ds):
    recs = json.load(open(EHR / f'{ds}_{task}_samples_test.json'))
    bags = [_bag(r) for r in recs]
    y = np.array([int(r['label']) for r in recs])
    return bags, y


def design_matrix(bags, vocab=None, min_df=5):
    if vocab is None:
        from collections import Counter
        c = Counter()
        for b in bags:
            c.update(b)
        kept = [code for code, n in c.items() if n >= min_df]
        vocab = {code: i for i, code in enumerate(kept)}
    X = np.zeros((len(bags), len(vocab)), dtype=np.float32)
    for i, b in enumerate(bags):
        for code in b:
            j = vocab.get(code)
            if j is not None:
                X[i, j] = 1.0
    return X, vocab


def cv_auroc(task, ds, folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    bags, y = load_cell(task, ds)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs, aps = [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        Xtr, vocab = design_matrix([bags[i] for i in tr], min_df=5)
        Xte, _ = design_matrix([bags[i] for i in te], vocab=vocab)
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
        clf.fit(Xtr, y[tr])
        s = clf.predict_proba(Xte)[:, 1]
        aucs.append(roc_auc_score(y[te], s))
        aps.append(average_precision_score(y[te], s))
    return (np.mean(aucs), np.std(aucs), np.mean(aps),
            int(y.sum()), len(y), len(vocab))


def main():
    print(f"{'cell':22} {'n':>5} {'pos%':>5} {'nfeat':>6} "
          f"{'AUROC':>14} {'AUPRC':>6} {'base':>6}")
    for task, ds in CELLS:
        auc, sd, ap, pos, n, nfeat = cv_auroc(task, ds)
        base = pos / n
        print(f"{task+' '+ds:22} {n:>5} {100*base:>5.1f} {nfeat:>6} "
              f"{auc:>6.3f}+/-{sd:>5.3f} {ap:>6.3f} {base:>6.3f}")
    print("\nbag-of-codes (conditions+procedures+drugs), 5-fold stratified CV, "
          "class-weight balanced, min_df=5. AUROC>.5 => outcome is linearly "
          "recoverable from index-admission codes.")


if __name__ == '__main__':
    main()
