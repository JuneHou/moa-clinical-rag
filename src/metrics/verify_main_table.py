#!/usr/bin/env python3
"""
Verify the OUR (open, training-free) rows of the main results table against the
logs. Each row = a +RAG +similar-patient condition; single = one analyst, multi =
role-specialized debate, D = oss analysts + qwen integrator. Reports Acc / Macro-F1
/ Sens (%) and diffs against the table values typed below. Aggregate only.
"""
import glob, json
import numpy as np

RES = str(REPO_ROOT / 'results')
# row -> dir template
ROWS = {
    'oss':        'condition_single_oss_sim_rag_or_{t}_{ds}',
    'oss multi':  'condition_A_oss_{t}_{ds}',
    'Qwen':       'condition_single_qwen_sim_rag_{t}_{ds}',
    'Qwen multi': 'condition_qwen_multi_sim_rag_{t}_{ds}',
    'D':          'condition_D_oss_qwen_int_{t}_{ds}',
}
CELLS = [('IV-Mort', 'mortality', 'mimic4'), ('III-Mort', 'mortality', 'mimic3'),
         ('IV-Read', 'readmission', 'mimic4'), ('III-Read', 'readmission', 'mimic3')]

# table values typed from the LaTeX (Acc, MacroF1, Sens) per row per cell
TABLE = {
 ('oss','IV-Mort'):(71.6,52.8,22.1), ('oss','III-Mort'):(61.2,42.0,33.3),
 ('oss','IV-Read'):(47.7,47.7,48.8), ('oss','III-Read'):(43.8,43.1,49.6),
 ('oss multi','IV-Mort'):(78.7,54.4,14.7), ('oss multi','III-Mort'):(74.4,46.9,22.2),
 ('oss multi','IV-Read'):(47.5,47.2,43.5), ('oss multi','III-Read'):(48.8,48.8,42.1),
 ('Qwen','IV-Mort'):(37.4,37.4,94.7), ('Qwen','III-Mort'):(11.4,11.4,98.1),
 ('Qwen','IV-Read'):(46.8,34.3,97.2), ('Qwen','III-Read'):(54.6,35.5,99.5),
 ('Qwen multi','IV-Mort'):(65.6,58.0,60.0), ('Qwen multi','III-Mort'):(40.0,33.0,72.2),
 ('Qwen multi','IV-Read'):(49.9,41.0,95.3), ('Qwen multi','III-Read'):(54.8,39.4,96.0),
 ('D','IV-Mort'):(66.4,58.8,61.1), ('D','III-Mort'):(36.4,30.2,59.3),
 ('D','IV-Read'):(46.1,34.7,94.5), ('D','III-Read'):(53.4,36.2,96.2),
}


def metrics(d):
    y, pred = [], []
    for f in glob.glob(d + '/logs/*.json'):
        o = json.load(open(f)); yi = o.get('label'); pr = o.get('prediction')
        p = o.get('mortality_probability')
        if yi is None or (pr is None and p is None):
            continue
        y.append(int(yi)); pred.append(int(pr) if pr is not None else int(p >= .5))
    y = np.array(y); pred = np.array(pred)
    tp = int(((y==1)&(pred==1)).sum()); fp = int(((y==0)&(pred==1)).sum())
    fn = int(((y==1)&(pred==0)).sum()); tn = int(((y==0)&(pred==0)).sum())
    n = len(y)
    sens = tp/(tp+fn) if tp+fn else 0
    pp = tp/(tp+fp) if tp+fp else 0
    f1p = 2*pp*sens/(pp+sens) if pp+sens else 0
    pn = tn/(tn+fn) if tn+fn else 0; rn = tn/(tn+fp) if tn+fp else 0
    f1n = 2*pn*rn/(pn+rn) if pn+rn else 0
    return dict(acc=100*(tp+tn)/n, macro=100*(f1p+f1n)/2, sens=100*sens, n=n)


def main():
    print(f"{'row':12} {'cell':9} | {'Acc(t/c)':>13} {'F1(t/c)':>13} {'Sens(t/c)':>13}  flag")
    bad = 0
    for row, tmpl in ROWS.items():
        for cname, t, ds in CELLS:
            m = metrics(f"{RES}/{tmpl.format(t=t, ds=ds)}")
            ta, tf, ts = TABLE[(row, cname)]
            ca, cf, cs = m['acc'], m['macro'], m['sens']
            flags = []
            if abs(ta-ca) > 0.6: flags.append('ACC')
            if abs(tf-cf) > 0.6: flags.append('F1')
            if abs(ts-cs) > 0.6: flags.append('SENS')
            if flags: bad += 1
            mark = ('  <<< ' + ','.join(flags)) if flags else 'ok'
            print(f"{row:12} {cname:9} | {ta:6.1f}/{ca:6.1f} {tf:6.1f}/{cf:6.1f} "
                  f"{ts:6.1f}/{cs:6.1f}  {mark}")
    print(f"\n{bad} cell-values disagree with the table by >0.6 (t=table, c=computed).")


if __name__ == '__main__':
    main()
