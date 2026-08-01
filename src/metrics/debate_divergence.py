#!/usr/bin/env python3
"""
H6 deciding test: does the debate help BECAUSE the two contrastive analysts
diverge in a RESOLVABLE way -- and does that pay off only on the signal-rich task?

For multi-agent logs we have the two analysts' reasoning (gpt_analyst1/2). Define
analyst divergence = 1 - cos(analyst1, analyst2) (MedCPT article encoder; lexical
1 - token-Jaccard as fallback). On samples shared with the single-agent stage,
bin by divergence tercile and report single_acc, multi_acc, and the debate gap
(multi - single) per tercile, per task. If debate's value is "resolvable
disagreement", the gap should RISE with divergence on mortality and stay flat on
readmission. We also report the divergence DISTRIBUTION per task to separate
"analysts don't diverge" from "divergence doesn't help".

Reuses _analysis_common.{load,sim,lex,auc}. Aggregate only.
"""
from __future__ import annotations
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _analysis_common as C

CELLS = [('mortality', 'mimic3'), ('mortality', 'mimic4'),
         ('readmission', 'mimic3'), ('readmission', 'mimic4')]


def divergence(a1, a2):
    e = C.sim(a1, 'article', a2, 'article')
    if e == e:           # cached embedding available
        return 1.0 - e, 'emb'
    lx = C.lex(a1, a2)
    return (1.0 - lx, 'lex') if lx == lx else (np.nan, 'na')


def main():
    for m in ['oss', 'qwen']:
        print(f"\n################ {m.upper()} ################")
        print(f"{'cell':20} {'divmean':>7} {'tercile':>8} {'n':>4} "
              f"{'single':>7} {'multi':>7} {'gap':>6}")
        for t, ds in CELLS:
            single = C.load('single', m, t, ds)
            multi = C.load('multi', m, t, ds)
            if not single or not multi:
                print(f"{t+' '+ds:20} -- missing stage --")
                continue
            shared = set(single) & set(multi)
            rows = []
            for s in shared:
                dv, _ = divergence(multi[s].get('analyst1', ''), multi[s].get('analyst2', ''))
                if dv == dv:
                    rows.append((dv, single[s]['correct'], multi[s]['correct']))
            if len(rows) < 30:
                print(f"{t+' '+ds:20} too few divergence rows ({len(rows)})")
                continue
            dvs = np.array([r[0] for r in rows])
            q1, q2 = np.quantile(dvs, [1/3, 2/3])
            divmean = dvs.mean()
            for lab, lo, hi in [('low', -np.inf, q1), ('mid', q1, q2), ('high', q2, np.inf)]:
                grp = [r for r in rows if lo <= r[0] < hi] if lab != 'high' else [r for r in rows if r[0] >= lo]
                if not grp:
                    continue
                sa = np.mean([r[1] for r in grp]); ma = np.mean([r[2] for r in grp])
                print(f"{t+' '+ds:20} {divmean:7.3f} {lab:>8} {len(grp):>4} "
                      f"{sa:7.3f} {ma:7.3f} {ma-sa:+6.3f}")


if __name__ == '__main__':
    main()
