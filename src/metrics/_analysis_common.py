"""
Shared helpers for the round-2 RAG-behavior analyses (P1 retrieval, P3 disease
alignment, P4 similar-patient/divergence).

Env-agnostic: NO heavy imports at module load (works under anaconda3 for the
notebooks AND under the medrag env for the embedding builder). MedCPT embeddings
are computed once by build_embeddings.py (medrag env, GPU) and cached sha1-keyed;
here we only LOAD the cache and look vectors up.

PHI: every function returns aggregate numbers / parsed COUNTS / embeddings — no
caller should print raw patient text. Disease *category* + clinical-item counts
are permitted covariates.
"""
from __future__ import annotations
import json, glob, re, hashlib, pickle
import os
from pathlib import Path
import numpy as np

ROOT = str(Path(os.environ.get("MOA_ROOT") or next(
    p for p in Path(__file__).resolve().parents if (p / "config").is_dir())))
RES  = ROOT + '/DAIH/results'
MANI = ROOT + '/KARE/gpt/manifests'
EMB  = Path(__file__).resolve().parent / '.emb_cache'

EXP = {('mortality','mimic3'):996, ('mortality','mimic4'):987,
       ('readmission','mimic3'):996, ('readmission','mimic4'):1013}
MCELLS = [('mortality','mimic3'), ('mortality','mimic4')]

# condition dir templates (same as the discrimination notebook)
COND = {
 'bare':  {'oss':'condition_H_bare_oss_{t}_{ds}',           'qwen':'condition_H_bare_qwen_{t}_{ds}'},
 'single':{'oss':'condition_single_oss_sim_rag_or_{t}_{ds}','qwen':'condition_single_qwen_sim_rag_{t}_{ds}'},
 'mnorag':{'oss':'condition_A_oss_norag_{t}_{ds}',          'qwen':'condition_qwen_multi_norag_{t}_{ds}'},
 'multi': {'oss':'condition_A_oss_{t}_{ds}',                'qwen':'condition_qwen_multi_sim_rag_{t}_{ds}'},
}
# final-answer text field per stage
FINAL = {'bare':'single_agent_output', 'single':'single_agent_final',
         'mnorag':'gpt_integrator_final', 'multi':'gpt_integrator_final'}

# ----------------------------------------------------------------------------- loading
def auc(L, S):
    L = np.asarray(L); S = np.asarray(S)
    o = np.argsort(S, kind='mergesort'); sr = S[o]
    ranks = np.empty(len(S)); i = 0
    while i < len(S):
        j = i
        while j < len(S) and sr[j] == sr[i]: j += 1
        ranks[i:j] = (i+j-1)/2 + 1; i = j
    r = np.empty(len(S)); r[o] = ranks
    pos = (L == 1); npv = int(pos.sum()); nn = int((~pos).sum())
    return float('nan') if not npv or not nn else (r[pos].sum() - npv*(npv+1)/2) / (npv*nn)

def load(stage, m, t, ds, require_complete=True):
    """Return {sample_id: {...}} with y,p,pred,correct + stage-specific raw text
    fields (final, query, docs, analysts). Returns None if cell missing/incomplete."""
    d = f"{RES}/{COND[stage][m].format(t=t, ds=ds)}/logs"
    fs = glob.glob(d + '/*.json')
    if not fs:
        return None
    out = {}
    for f in fs:
        o = json.load(open(f))
        y = o.get('label'); p = o.get('mortality_probability')
        if y is None or p is None:
            continue
        sid = o['sample_id']; pr = o.get('prediction')
        pred = int(pr) if pr is not None else int(p >= 0.5)
        rec = {'y': int(y), 'p': float(p), 'pred': pred, 'correct': int(pred == int(y)),
               'final': o.get(FINAL[stage]) or ''}
        if stage == 'single':
            rec['query']  = o.get('search_query_medcorp') or ''
            rec['docs']   = o.get('retrieved_docs') or ''      # concatenated string blob
            rec['called'] = bool(o.get('called_retriever'))
        elif stage == 'multi':
            rec['query']    = o.get('gpt_query') or ''
            rec['docs']     = o.get('gpt_docs') or []           # [{rank,content,score}]
            rec['analyst1'] = o.get('gpt_analyst1') or ''
            rec['analyst2'] = o.get('gpt_analyst2') or ''
            rec['called']   = bool(o.get('called_retriever'))
        elif stage == 'mnorag':
            rec['analyst1'] = o.get('gpt_analyst1') or ''
            rec['analyst2'] = o.get('gpt_analyst2') or ''
        out[sid] = rec
    if require_complete and len(out) < EXP[(t, ds)] * 0.98:
        return None
    return out

# ----------------------------------------------------------------------------- manifest / covariates
_MAN = {}
def manifest(t, ds):
    import pandas as pd
    key = (t, ds)
    if key not in _MAN:
        df = pd.read_parquet(f"{MANI}/fullset_{t}_{ds}.parquet")
        _MAN[key] = {r['sample_id']: r for _, r in df.iterrows()}
    return _MAN[key]

# coarse disease-category keyword sets (aggregate covariate; no record quoted)
DISEASE_KW = {
 'sepsis_infection': ['sepsis','septic','infection','bacteremia','pneumonia'],
 'cardiac':          ['heart failure','cardiac','myocardial','atrial','coronary','arrhythmia'],
 'respiratory':      ['respiratory failure','copd','pulmonary','ventilat','hypox'],
 'renal':            ['renal','kidney','dialysis','nephro'],
 'hepatic':          ['hepatic','liver','cirrhosis'],
 'cancer':           ['cancer','malignan','tumor','metasta','carcinoma','lymphoma'],
 'neuro':            ['stroke','seizure','encephalo','neuro'],
 'metabolic':        ['diabet','acidosis','electrolyte','sodium','potassium'],
}

def _section_items(ctx, section):
    """Count distinct items listed under '<section>:' lines across visits (counts only)."""
    items = set()
    for m in re.finditer(rf'{section}:\s*(.+)', ctx):
        for tok in re.split(r'[;,\n]', m.group(1)):
            tok = tok.strip().lower()
            if 2 < len(tok) < 80:
                items.add(tok)
    return items

def cov(ctx):
    """Aggregate case-complexity covariates + disease flags from a patient_context string."""
    ctx = ctx or ''
    conds = _section_items(ctx, 'Conditions')
    procs = _section_items(ctx, 'Procedures')
    meds  = _section_items(ctx, 'Medications')
    low = ctx.lower()
    flags = {f'dz_{k}': int(any(w in low for w in ws)) for k, ws in DISEASE_KW.items()}
    return {'n_visits': len(re.findall(r'Visit\s*\d+', ctx)),
            'n_cond': len(conds), 'n_proc': len(procs), 'n_med': len(meds),
            'n_items': len(conds)+len(procs)+len(meds), 'ctx_len': len(ctx),
            'disease_terms': ' '.join(sorted(conds)), **flags}

def disease_category(covrow):
    """Single dominant category label for stratification (first flagged, else 'other')."""
    for k in DISEASE_KW:
        if covrow.get(f'dz_{k}'):
            return k
    return 'other'

def parse_similar_items(text):
    """Clinical-item sets for a similar-patient block (for jaccard match-quality)."""
    text = text or ''
    return (_section_items(text, 'Conditions'),
            _section_items(text, 'Procedures'),
            _section_items(text, 'Medications'))

def jaccard(a: set, b: set):
    if not a and not b: return float('nan')
    u = len(a | b)
    return len(a & b) / u if u else float('nan')

def jaccard_items(ctx_a, ctx_b):
    """Mean Jaccard over Conditions/Procedures/Medications between two context blobs."""
    ca, pa, ma = parse_similar_items(ctx_a)
    cb, pb, mb = parse_similar_items(ctx_b)
    js = [jaccard(ca, cb), jaccard(pa, pb), jaccard(ma, mb)]
    js = [x for x in js if x == x]
    return float(np.mean(js)) if js else float('nan')

# ----------------------------------------------------------------------------- lexical
_WORD = re.compile(r'[a-z]{3,}')
def lex(t1, t2):
    """Token-Jaccard overlap (grounding proxy, no model)."""
    a = set(_WORD.findall((t1 or '').lower())); b = set(_WORD.findall((t2 or '').lower()))
    if not a or not b: return float('nan')
    return len(a & b) / len(a | b)

# ----------------------------------------------------------------------------- embeddings (cache only)
def sha(s): return hashlib.sha1((s or '').encode('utf-8', 'ignore')).hexdigest()

_CACHE = {}
def _load_cache(kind):
    if kind not in _CACHE:
        p = EMB / f'{kind}.pkl'
        _CACHE[kind] = pickle.load(open(p, 'rb')) if p.exists() else {}
    return _CACHE[kind]

def vec(text, kind):
    """kind in {'query','article'}. Returns cached L2-normalized vector or None."""
    return _load_cache(kind).get(sha(text))

def cos(a, b):
    if a is None or b is None: return float('nan')
    return float(np.dot(a, b))   # vectors are pre-normalized at build time

def sim(t1, k1, t2, k2):
    return cos(vec(t1, k1), vec(t2, k2))
