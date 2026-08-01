#!/usr/bin/env python3
"""
Build the MedCPT embedding cache for the round-2 analyses (P1/P3/P4).

Run from the medrag env (has transformers + GPU). MedCPT is a two-tower model:
  - Query-Encoder   embeds short "query-like" text  -> query.pkl
  - Article-Encoder embeds "document-like" text     -> article.pkl
Both with CLS pooling + L2 normalization, matching how MedRAG retrieves
(relevance = dot(query_vec, article_vec)). The anaconda notebooks only READ the
caches via _analysis_common.vec()/sim().

Idempotent: only embeds sha1s missing from the existing cache.

Usage:
  CUDA_VISIBLE_DEVICES=0 python build_embeddings.py
"""
import os, sys, pickle, hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _analysis_common as A

EMB = HERE / '.emb_cache'; EMB.mkdir(exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
CELLS = [('mortality','mimic3'), ('mortality','mimic4'),
         ('readmission','mimic3'), ('readmission','mimic4')]

def sha(s): return hashlib.sha1((s or '').encode('utf-8','ignore')).hexdigest()

def collect():
    """Return (query_texts:set, article_texts:set) over all in-scope cells."""
    q, art = set(), set()
    for t, ds in CELLS:
        man = A.manifest(t, ds)
        for r in man.values():
            c = A.cov(r['patient_context'])
            if c['disease_terms']: q.add(c['disease_terms'])
            art.add(r['patient_context'])
            art.add(r['positive_similars']); art.add(r['negative_similars'])
        for m in ('oss','qwen'):
            S = A.load('single', m, t, ds)
            if S:
                for rec in S.values():
                    if rec['query']: q.add(rec['query'])
                    if rec['docs']:  art.add(rec['docs'])          # single doc blob
            for stg in ('multi','mnorag'):
                M = A.load(stg, m, t, ds)
                if not M: continue
                for rec in M.values():
                    if rec.get('query'): q.add(rec['query'])
                    for d in (rec.get('docs') or []):
                        if d.get('content'): art.add(d['content'])
                    if rec.get('analyst1'): art.add(rec['analyst1'])
                    if rec.get('analyst2'): art.add(rec['analyst2'])
    q.discard(''); art.discard('')
    return q, art

def embed(model_name, texts, cache_path, batch=32, maxlen=512):
    cache = pickle.load(open(cache_path,'rb')) if cache_path.exists() else {}
    todo = [t for t in texts if sha(t) not in cache]
    print(f"[{model_name}] cached={len(cache)} todo={len(todo)} (of {len(texts)} unique)", flush=True)
    if not todo:
        return cache
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(DEV).eval().half() if DEV=='cuda' \
            else AutoModel.from_pretrained(model_name).eval()
    with torch.no_grad():
        for i in range(0, len(todo), batch):
            chunk = todo[i:i+batch]
            enc = tok(chunk, truncation=True, max_length=maxlen, padding=True, return_tensors='pt').to(DEV)
            cls = model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
            cls /= (np.linalg.norm(cls, axis=1, keepdims=True) + 1e-12)
            for tx, v in zip(chunk, cls):
                cache[sha(tx)] = v.astype(np.float32)
            if (i // batch) % 20 == 0:
                print(f"  {model_name.split('/')[-1]}: {i+len(chunk)}/{len(todo)}", flush=True)
                pickle.dump(cache, open(cache_path,'wb'))   # checkpoint
    pickle.dump(cache, open(cache_path,'wb'))
    print(f"[{model_name}] wrote {len(cache)} -> {cache_path}", flush=True)
    del model; torch.cuda.empty_cache() if DEV=='cuda' else None
    return cache

if __name__ == '__main__':
    print(f"device={DEV}", flush=True)
    qtexts, atexts = collect()
    print(f"unique query texts={len(qtexts)}  article texts={len(atexts)}", flush=True)
    embed('ncbi/MedCPT-Query-Encoder',   qtexts, EMB/'query.pkl')
    embed('ncbi/MedCPT-Article-Encoder', atexts, EMB/'article.pkl')
    print("DONE")
