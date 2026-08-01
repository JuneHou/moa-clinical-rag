#!/usr/bin/env python3
"""
Transcode DAIH qwen-multi JSON logs (condition_qwen_multi_sim_rag_{cell}) into the
KARE `debate_responses_{sid}.log` format that the factorial runners' qwen loaders
(gpt_utils.load_qwen_debate_history) expect. Lets B/C/E/F run on cells that lack
native KARE qwen debate logs (mort·m4, readmission) WITHOUT live retrieval.

The parser keys on: 'BATCH RESPONSE from MORTALITY_RISK_ASSESSOR ... Full response:'
(analyst1), the same for 'PROTECTIVE_FACTOR_ANALYST' (analyst2, bounded by an
'INTEGRATOR' marker), and <search>/<information> tags (retrieval). We emit exactly
that. Aggregate code only; clinical text is copied verbatim into local .log files
(not printed). No model calls.
"""
from __future__ import annotations
import sys, json, glob
from pathlib import Path
import pandas as pd

RES = REPO_ROOT / 'results'
MAN = REPO_ROOT / 'manifests'
OUT = RES / '_qwenlog_transcoded'

CELLS = {
 'mort_mimic4':  ('condition_qwen_multi_sim_rag_mortality_mimic4', 'samples_mort_mimic4_n100.csv'),
 'readm_mimic3': ('condition_qwen_multi_sim_rag_readmission_mimic3', 'samples_readm_mimic3_labeldist_n100.csv'),
 'readm_mimic4': ('condition_qwen_multi_sim_rag_readmission_mimic4', 'samples_readm_mimic4_labeldist_n100.csv'),
}


def docs_to_text(docs):
    if isinstance(docs, str):
        return docs
    if isinstance(docs, list):
        parts = []
        for d in docs:
            if isinstance(d, dict):
                parts.append(str(d.get('content', '')))
            else:
                parts.append(str(d))
        return "\n".join(parts)
    return ""


def transcode_cell(cell, src_dir, manifest):
    ids = set(pd.read_csv(MAN / manifest)['sample_id'].astype(str))
    out_dir = OUT / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ok = n_rag = 0
    for f in glob.glob(str(RES / src_dir / 'logs' / '*.json')):
        o = json.load(open(f))
        sid = str(o.get('sample_id'))
        if sid not in ids:
            continue
        a1 = o.get('gpt_analyst1') or ''
        a2 = o.get('gpt_analyst2') or ''
        called = bool(o.get('called_retriever'))
        query = o.get('gpt_query') or ''
        docs = docs_to_text(o.get('gpt_docs'))
        lines = [
            "BATCH RESPONSE from MORTALITY_RISK_ASSESSOR",
            "=" * 40,
            f"Full response: {a1}",
            "",
            "BATCH RESPONSE from PROTECTIVE_FACTOR_ANALYST",
            "=" * 40,
            f"Full response: {a2}",
            "",
            "INTEGRATOR",
        ]
        if called and (query or docs):
            lines += [f"<search>{query}</search>", f"<information>{docs}</information>"]
            n_rag += 1
        (out_dir / f"debate_responses_{sid}.log").write_text("\n".join(lines), encoding='utf-8')
        n_ok += 1
    print(f"{cell}: wrote {n_ok}/{len(ids)} logs ({n_rag} with retrieval) -> {out_dir}")
    missing = ids - {Path(p).stem.replace('debate_responses_', '')
                     for p in glob.glob(str(out_dir / '*.log'))}
    if missing:
        print(f"  WARNING: {len(missing)} manifest IDs had no qwen-multi source log: {list(missing)[:5]}")


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for cell, (src, man) in CELLS.items():
        if only and cell != only:
            continue
        transcode_cell(cell, src, man)


if __name__ == '__main__':
    main()
