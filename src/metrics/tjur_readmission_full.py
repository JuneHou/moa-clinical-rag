#!/usr/bin/env python3
"""
Full Tjur's D + AUROC (with 2000-resample bootstrap 95% CIs) for ALL readmission
conditions -- bare / single / multi, both models, both datasets -- to check what
the main Tjur table is missing. Mirrors the mortality block's 6-rows-per-cell.
Aggregate only; reads existing logs.
"""
import glob, json
import numpy as np

RES = str(REPO_ROOT / 'results')
COND = {
 'bare':  {'oss':'condition_H_bare_oss_{t}_{ds}',           'qwen':'condition_H_bare_qwen_{t}_{ds}'},
 'single':{'oss':'condition_single_oss_sim_rag_or_{t}_{ds}','qwen':'condition_single_qwen_sim_rag_{t}_{ds}'},
 'multi': {'oss':'condition_A_oss_{t}_{ds}',                'qwen':'condition_qwen_multi_sim_rag_{t}_{ds}'},
}


def load(stage, m, ds, t='readmission'):
    y, p = [], []
    for f in glob.glob(f"{RES}/{COND[stage][m].format(t=t, ds=ds)}/logs/*.json"):
        o = json.load(open(f)); yi = o.get('label'); pp = o.get('mortality_probability')
        if yi is None or pp is None:
            continue
        y.append(int(yi)); p.append(float(pp))
    return np.array(y), np.array(p)


def auc(y, p):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float('nan')
    o = np.argsort(p, kind='mergesort'); r = np.empty(len(p)); r[o] = np.arange(1, len(p)+1)
    # tie-correct via average ranks
    sp = p[o]; i = 0
    while i < len(p):
        j = i
        while j < len(p) and sp[j] == sp[i]:
            j += 1
        r[o[i:j]] = (i+j-1)/2 + 1; i = j
    npos = (y == 1).sum(); nneg = (y == 0).sum()
    return (r[y == 1].sum() - npos*(npos+1)/2) / (npos*nneg)


def tjur(y, p):
    return p[y == 1].mean() - p[y == 0].mean()


def boot(y, p, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ys, ps = y[idx], p[idx]
        if (ys == 1).any() and (ys == 0).any():
            vals.append(fn(ys, ps))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return lo, hi


def star(lo, hi, null):
    return '*' if (lo > null or hi < null) else ' '


def main():
    print(f"{'cell':10} {'cond':12} {'Tjur D [95% CI]':>26} {'AUROC [95% CI]':>24}")
    for ds in ['mimic4', 'mimic3']:
        for m in ['oss', 'qwen']:
            for stage in ['bare', 'single', 'multi']:
                y, p = load(stage, m, ds)
                if not len(y):
                    print(f"readm {ds[-1]} {m+' '+stage:12} -- missing --"); continue
                d = tjur(y, p); a = auc(y, p)
                dl, dh = boot(y, p, tjur); al, ah = boot(y, p, auc)
                print(f"readm {ds[-1]:3} {m+' '+stage:12} "
                      f"{d:+.3f} [{dl:+.3f},{dh:+.3f}]{star(dl,dh,0)} "
                      f"{a:.3f} [{al:.3f},{ah:.3f}]{star(al,ah,0.5)}")
        print()


if __name__ == '__main__':
    main()
