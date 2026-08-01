#!/usr/bin/env python3
"""
H4 deciding test: do the retrieved similar-patient EXEMPLARS carry outcome signal
for one task but not the other?

Each query has a positive-outcome exemplar (nearest label-1 neighbor) and a
negative-outcome exemplar (nearest label-0 neighbor) in the manifest. If the
similarity space aligns with the outcome, a truly-positive query should sit
closer to its positive exemplar than to its negative one. So:
    score(q) = sim(q, positive_exemplar) - sim(q, negative_exemplar)
should have AUROC > .5 against the true label -- for a signal-rich task. We
measure this with (a) lexical clinical-item Jaccard (self-contained) and
(b) MedCPT cosine (cached).

Then we LINK it to the similar-patient module: split the nosim->sim prediction
transitions by whether the exemplar ordering was CORRECT for that sample, to see
whether the module's fixes concentrate where exemplars are informative.

Reuses _analysis_common.{manifest,jaccard_items,sim,auc,load}. Aggregate only.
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


def _load_simple(tmpl, m, t, ds):
    fs = glob.glob(f"{C.RES}/{tmpl[m].format(t=t, ds=ds)}/logs/*.json")
    out = {}
    for f in fs:
        o = json.load(open(f))
        y, p = o.get('label'), o.get('mortality_probability')
        if y is None or p is None:
            continue
        pr = o.get('prediction')
        pred = int(pr) if pr is not None else int(p >= .5)
        out[o['sample_id']] = {'y': int(y), 'correct': int(pred == int(y))}
    return out


def exemplar_scores(t, ds):
    man = C.manifest(t, ds)
    y, s_lex, s_emb = [], [], []
    sid_order = []
    for sid, r in man.items():
        ctx = r['patient_context']; pos = r['positive_similars']; neg = r['negative_similars']
        lj_p = C.jaccard_items(ctx, pos); lj_n = C.jaccard_items(ctx, neg)
        ej_p = C.sim(ctx, 'article', pos, 'article'); ej_n = C.sim(ctx, 'article', neg, 'article')
        y.append(int(r['label']))
        s_lex.append((lj_p - lj_n) if (lj_p == lj_p and lj_n == lj_n) else np.nan)
        s_emb.append((ej_p - ej_n) if (ej_p == ej_p and ej_n == ej_n) else np.nan)
        sid_order.append(sid)
    return (np.array(y), np.array(s_lex), np.array(s_emb), sid_order, man)


def main():
    print("== H4a: nearest-exemplar predictor AUROC (score = sim_to_pos - sim_to_neg) ==")
    print(f"{'cell':20} {'AUROC_lex':>9} {'AUROC_emb':>9} {'cover_emb':>9}")
    cache = {}
    for t, ds in CELLS:
        y, sl, se, sids, man = exemplar_scores(t, ds)
        cache[(t, ds)] = (y, sl, se, sids, man)
        m_lex = ~np.isnan(sl); m_emb = ~np.isnan(se)
        a_lex = C.auc(y[m_lex], sl[m_lex]) if m_lex.sum() else float('nan')
        a_emb = C.auc(y[m_emb], se[m_emb]) if m_emb.sum() else float('nan')
        print(f"{t+' '+ds:20} {a_lex:9.3f} {a_emb:9.3f} {m_emb.mean():9.2f}")

    print("\n== H4b: does the sim module's effect track exemplar correctness? ==")
    print("   exemplar 'correct' = sign(sim_pos - sim_neg) matches label (lexical).")
    print(f"{'model cell':26} {'grp':>9} {'n':>5} {'fix':>4} {'brk':>4} {'net':>5}")
    for m in ['oss', 'qwen']:
        for t, ds in CELLS:
            y, sl, se, sids, man = cache[(t, ds)]
            a = _load_simple(NOSIM, m, t, ds); b = _load_simple(SIM, m, t, ds)
            shared = set(a) & set(b) & set(sids)
            # exemplar correctness per sid (lexical)
            ex = {}
            for i, sid in enumerate(sids):
                if np.isnan(sl[i]) or sl[i] == 0:
                    continue
                ex[sid] = int((sl[i] > 0) == (y[i] == 1))
            for grp, want in [('exempl_OK', 1), ('exempl_BAD', 0)]:
                sub = [s for s in shared if ex.get(s) == want]
                fix = sum(1 for s in sub if not a[s]['correct'] and b[s]['correct'])
                brk = sum(1 for s in sub if a[s]['correct'] and not b[s]['correct'])
                print(f"{m+' '+t+' '+ds:26} {grp:>9} {len(sub):>5} {fix:>4} {brk:>4} {fix-brk:>+5}")


if __name__ == '__main__':
    main()
