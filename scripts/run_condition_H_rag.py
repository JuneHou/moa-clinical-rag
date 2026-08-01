#!/usr/bin/env python3
"""
Condition H'+RAG — single-agent WITH retrieval, NO debate.

The agent reads only the Target patient context, optionally queries UMLS/MedCorp
for clinical evidence, then emits the probability. No debate, no separate analysts.
This isolates the value of the 3-agent topology by comparing:

  H' bare  (single agent, no RAG)    ← already run
  H'+RAG   (single agent, with RAG)  ← this script
  G-CoT    (3-agent, no RAG)
  G-RAG    (3-agent, with RAG)

All four hold model (Qwen2.5-7B) and dataset fixed; only topology and retrieval vary.

Two LLM calls per patient:
  Call 1: patient context -> model generates analysis + optional <search_*> tags
  (script retrieves if tags found, injects <information>...</information>)
  Call 2: full context + docs -> model emits final probability

Usage:
    cd <repo root>
    CUDA_VISIBLE_DEVICES=0 python DAIH/experiments/run_condition_H_rag.py \\
        --task mortality --dataset mimic3 --gpu_id 0

    # 4-GPU parallel:
    bash DAIH/experiments/run_H_rag_4gpu.sh
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(os.environ.get("MOA_ROOT") or next(
    p for p in Path(__file__).resolve().parents if (p / "config").is_dir()))
AGENTS_DIR = REPO_ROOT / "src" / "agents"
MANIFEST_DIR = Path(os.environ.get("MOA_MANIFEST_DIR", REPO_ROOT / "manifests"))
DATASETS_DIR = REPO_ROOT / "src" / "datasets"
MEDRAG_ROOT = Path("${MEDRAG_DIR}")

sys.path.insert(0, str(AGENTS_DIR))
sys.path.insert(0, str(DATASETS_DIR))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(MEDRAG_ROOT))
sys.path.insert(0, str(MEDRAG_ROOT / "src"))

from gpt_utils import initialize_medrag, retrieve_documents, format_retrieved_docs, extract_probabilities  # noqa: E402
import task_config  # noqa: E402

DEFAULT_QWEN = "Qwen/Qwen2.5-7B-Instruct"

# Serializes MedRAG retrieval when samples run concurrently (openrouter backend).
# Generation (the bottleneck) stays parallel; retrieval is fast so locking is cheap.
_RETRIEVE_LOCK = threading.Lock()


def parse_search_queries(text: str) -> Dict[str, Optional[str]]:
    """Extract <search_medcorp> and/or <search_umls> queries from model output."""
    medcorp = re.search(r'<search_medcorp>\s*(.*?)\s*</search_medcorp>', text, re.DOTALL)
    umls = re.search(r'<search_umls>\s*(.*?)\s*</search_umls>', text, re.DOTALL)
    # Also handle plain <search> tag (SearchR1 format) as medcorp fallback
    plain = re.search(r'<search>\s*(.*?)\s*</search>', text, re.DOTALL)
    return {
        "medcorp": medcorp.group(1).strip() if medcorp else (plain.group(1).strip() if plain else None),
        "umls": umls.group(1).strip() if umls else None,
    }


def truncate_at_last_search_tag(text: str) -> str:
    """Truncate model output after the last closing search tag."""
    candidates = []
    for tag in ["</search_medcorp>", "</search_umls>", "</search>"]:
        pos = text.rfind(tag)
        if pos >= 0:
            candidates.append(pos + len(tag))
    if candidates:
        return text[:max(candidates)]
    return text


def _similars_block(pos_similar: Optional[str], neg_similar: Optional[str]) -> str:
    """Two retrieved similar patients (raw, labels kept) — same inputs the multi-agent
    analysts receive. Fixed order (positive=1, negative=2) to match analyst1=pos,
    analyst2=neg in the A'/G pipelines. Empty string when not used (bare H'+RAG)."""
    if not pos_similar and not neg_similar:
        return ""
    return f"""

## Similar Patient 1:
{pos_similar}

## Similar Patient 2:
{neg_similar}"""


def build_initial_prompt(
    system_prompt: str, target_context: str,
    pos_similar: Optional[str] = None, neg_similar: Optional[str] = None,
) -> str:
    return f"""{system_prompt}

## Target Patient:
{target_context}{_similars_block(pos_similar, neg_similar)}

Provide your clinical analysis:"""


def build_continuation_prompt(
    system_prompt: str,
    target_context: str,
    initial_response: str,
    retrieved_docs_text: str,
) -> str:
    # Call 2: system + target + the agent's own Call-1 analysis + retrieved docs.
    # NO similars repeated here — the agent's analysis already carries them forward.
    return f"""{system_prompt}

## Target Patient:
{target_context}

### Your Initial Analysis:
{initial_response}

<information>
{retrieved_docs_text}
</information>

Now provide your final assessment with:

MORTALITY PROBABILITY: X.XX (0.00 to 1.00)
SURVIVAL PROBABILITY: X.XX (0.00 to 1.00)

Note: The two probabilities MUST sum to exactly 1.00"""


def build_continuation_prompt_readmission(
    system_prompt: str,
    target_context: str,
    initial_response: str,
    retrieved_docs_text: str,
) -> str:
    # Call 2: see build_continuation_prompt — no similars repeated.
    return f"""{system_prompt}

## Target Patient:
{target_context}

### Your Initial Analysis:
{initial_response}

<information>
{retrieved_docs_text}
</information>

Now provide your final assessment with:

READMISSION PROBABILITY: X.XX (0.00 to 1.00)
NO-READMISSION PROBABILITY: X.XX (0.00 to 1.00)

Note: The two probabilities MUST sum to exactly 1.00"""


def process_sample(
    sample: Dict[str, Any],
    qwen,
    medrag,
    system_prompt: str,
    task: str,
    model: str,
    k: int = 8,
    max_tokens: int = 32768,
    temperature: float = 0.7,
    include_similars: bool = False,
) -> Dict[str, Any]:
    sid = sample["sample_id"]
    result = {
        "sample_id": sid,
        "label": int(sample["label"]),
        "model": model,
        "include_similars": include_similars,
        "single_agent_initial": None,
        "search_query_medcorp": None,
        "search_query_umls": None,
        "called_retriever": False,
        "retrieved_docs": None,
        "single_agent_final": None,
        "mortality_probability": None,
        "survival_probability": None,
        "prediction": None,
        "error": None,
    }
    try:
        target_context = sample["patient_context"]
        # Same two retrieved similar patients the multi-agent analysts receive (raw,
        # labels kept per design decision). None for bare H'+RAG.
        pos_similar = sample.get("positive_similars") if include_similars else None
        neg_similar = sample.get("negative_similars") if include_similars else None

        # Call 1: initial analysis + optional search tags
        initial_prompt = build_initial_prompt(system_prompt, target_context, pos_similar, neg_similar)
        initial_response = qwen(initial_prompt, max_tokens=8192, temperature=temperature)
        result["single_agent_initial"] = initial_response

        # Parse search queries
        queries = parse_search_queries(initial_response)
        result["search_query_medcorp"] = queries["medcorp"]
        result["search_query_umls"] = queries["umls"]

        # Retrieve if query found
        docs_text = None
        if queries["medcorp"] and medrag:
            truncated = truncate_at_last_search_tag(initial_response)
            with _RETRIEVE_LOCK:
                docs = retrieve_documents(medrag, queries["medcorp"], k=k)
            if docs:
                docs_text = format_retrieved_docs(docs)
                result["called_retriever"] = True
                result["retrieved_docs"] = docs_text

        # Call 2: final prediction
        if docs_text:
            if task == "readmission":
                final_prompt = build_continuation_prompt_readmission(
                    system_prompt, target_context, truncated, docs_text
                )
            else:
                final_prompt = build_continuation_prompt(
                    system_prompt, target_context, truncated, docs_text
                )
        else:
            # No retrieval — just continue from initial response
            final_prompt = initial_prompt + initial_response + "\n\nNow provide your final assessment:"
        final_response = qwen(final_prompt, max_tokens=max_tokens, temperature=temperature)
        result["single_agent_final"] = final_response

        probs = extract_probabilities(final_response)
        result["mortality_probability"] = probs["mortality_probability"]
        result["survival_probability"] = probs["survival_probability"]
        result["prediction"] = probs["prediction"]

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"

    if result["prediction"] is None:
        result["prediction"] = 1 - int(sample["label"])
        result["mortality_probability"] = 1.0 if result["prediction"] == 1 else 0.0
        result["survival_probability"] = 1.0 - result["mortality_probability"]

    return result


def main():
    p = argparse.ArgumentParser(
        description="Condition H'+RAG — single-agent WITH retrieval, NO debate"
    )
    p.add_argument("--task", type=str, default="mortality", choices=task_config.VALID_TASKS)
    p.add_argument("--dataset", type=str, default="mimic3", choices=task_config.VALID_DATASETS)
    p.add_argument("--backend", type=str, default="qwen", choices=["qwen", "oss", "openrouter"],
                   help="qwen = local Qwen2.5-7B vLLM; oss = gpt-oss-120b via ARC; "
                        "openrouter = Qwen2.5-7B via OpenRouter API (parallel, no local gen GPU)")
    p.add_argument("--include_similars", action="store_true",
                   help="Inject the two retrieved similar patients (matches multi-agent inputs)")
    p.add_argument("--force_search", action="store_true",
                   help="Require exactly one retrieval (matches A''s forced search; needed for "
                        "gpt-oss which rarely self-triggers <search>)")
    p.add_argument("--model", type=str, default=None,
                   help="default: Qwen2.5-7B (qwen), gpt-oss-120b (oss), qwen/qwen-2.5-7b-instruct (openrouter)")
    p.add_argument("--concurrency", type=int, default=1,
                   help="parallel samples (openrouter backend only; e.g. 16). Retrieval is locked.")
    p.add_argument("--provider", type=str, default=None,
                   help="OpenRouter provider slug(s) to pin, comma-separated (consistency)")
    p.add_argument("--api_key", type=str, default=None, help="override API key from env")
    p.add_argument("--full_data", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--k", type=int, default=8, help="MedRAG snippets per retrieval")
    p.add_argument("--retriever_name", type=str, default="MedCPT")
    p.add_argument("--retriever_device", type=str, default=None,
                   help="Device for MedRAG retriever (default: cuda:{gpu_id})")
    p.add_argument("--rpm", type=int, default=30, help="ARC rate limit (oss backend)")
    p.add_argument("--rph", type=int, default=1000)
    p.add_argument("--rp3h", type=int, default=3000)
    p.add_argument("--max_tokens", type=int, default=32768)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if args.model is None:
        from arc_client import DEFAULT_MODEL  # noqa: E402
        args.model = {"qwen": DEFAULT_QWEN, "oss": DEFAULT_MODEL,
                      "openrouter": "qwen/qwen-2.5-7b-instruct"}[args.backend]
    if args.full_data is None:
        args.full_data = str(MANIFEST_DIR
                             / f"fullset_{args.task}_{args.dataset}.parquet")
    if args.output_dir is None:
        # Name by MODEL not host: qwen+openrouter are both the Qwen single agent (vs
        # Qwen-multi); oss is the oss single agent (vs A'). condition_single_{model}_sim_rag
        # when similars injected (topology control); else the bare H'+RAG dir.
        model_tok = "oss" if args.backend == "oss" else "qwen"
        cond_tok = (f"single_{model_tok}_sim_rag" if args.include_similars
                    else f"H_rag_{model_tok}")
        args.output_dir = str(REPO_ROOT / "DAIH" / "results"
                              / f"condition_{cond_tok}_{args.task}_{args.dataset}")
    # When CUDA_VISIBLE_DEVICES is set externally, the requested GPU is remapped to
    # cuda:0 inside this process. Pass cuda:0 to MedRAG in that case.
    if args.retriever_device:
        retriever_device = args.retriever_device
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        retriever_device = "cuda:0"
    else:
        retriever_device = f"cuda:{args.gpu_id}"

    cfg = task_config.get_task(args.task)
    # --include_similars -> the combined single-agent prompt (compare to the two
    # similars + OPTIONAL agent-query search + integrate), the topology control vs
    # A'/Qwen-multi. Otherwise the bare H'+RAG prompt (optional, or forced).
    if args.include_similars:
        # combined prompt (compare both similars + integrate); forced search matches
        # A''s always-on retrieval (RAG held constant -> only topology differs).
        system_prompt = cfg["single_agent_combined_forced" if args.force_search else "single_agent_combined"]
    elif args.force_search:
        system_prompt = cfg["single_agent_rag_forced"]
    else:
        system_prompt = cfg["single_agent_rag"]

    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    title = ("SINGLE-AGENT + similars + RAG (topology control)" if args.include_similars
             else "CONDITION H'+RAG — single-agent WITH retrieval, NO debate")
    print(title)
    print(f"Backend:       {args.backend}   (model={args.model})")
    print(f"Similars:      {'INJECTED (target + 2 similar patients)' if args.include_similars else 'none (target only)'}")
    print(f"Task/dataset:  {args.task} / {args.dataset}")
    print(f"Output:        {out_dir}")
    if args.num_shards > 1:
        print(f"Shard:         {args.shard + 1} / {args.num_shards}  (GPU {args.gpu_id})")
    print("=" * 80, flush=True)

    # Load manifest and build pending list
    samples_df = pd.read_parquet(args.full_data)
    pending = []
    for _, row in samples_df.iterrows():
        sid = row["sample_id"]
        if (logs_dir / f"{sid}.json").exists():
            continue
        pending.append(row.to_dict())

    if args.num_shards > 1:
        pending = pending[args.shard :: args.num_shards]

    print(f"Pending: {len(pending)}" + (f"  (shard {args.shard}/{args.num_shards})" if args.num_shards > 1 else ""))

    if args.limit is not None:
        pending = pending[:args.limit]
        print(f"--limit={args.limit}; will process {len(pending)}")

    if not pending:
        print("Nothing to do.")
        return

    # Generation backend -> a uniform callable gen(prompt, max_tokens=, temperature=).
    if args.backend == "qwen":
        # lazy import so vLLM only loads for this backend
        from run_condition_D import QwenIntegrator  # noqa: E402
        print(f"Initializing Qwen: {args.model} on cuda:{args.gpu_id}")
        qwen = QwenIntegrator(model_name=args.model, gpu_id=args.gpu_id)
    elif args.backend == "openrouter":  # hosted Qwen via OpenRouter — parallelizable
        from openrouter_client import OpenRouterClient  # noqa: E402
        provider = None
        if args.provider:
            provider = {"order": [s.strip() for s in args.provider.split(",")], "allow_fallbacks": False}
        _orc = OpenRouterClient(api_key=args.api_key, model=args.model, provider=provider)
        def qwen(prompt, max_tokens=None, temperature=0.7):  # name kept for call sites
            return _orc.generate(prompt, max_tokens=max_tokens, temperature=temperature)
    else:  # oss via ARC API — generation needs no GPU (retriever still does)
        from arc_client import ARCClient  # noqa: E402
        print(f"Initializing ARC client: {args.model} (rpm={args.rpm})")
        _arc = ARCClient(model=args.model, rpm=args.rpm, rph=args.rph, rp3h=args.rp3h)
        def qwen(prompt, max_tokens=None, temperature=0.7):  # name kept for call sites
            return _arc.generate(prompt, max_tokens=max_tokens, temperature=temperature)

    # Initialize MedRAG
    print(f"Initializing MedRAG (MedCorp2 + {args.retriever_name} on {retriever_device})...")
    medrag = initialize_medrag(
        corpus_name="MedCorp2",
        retriever_name=args.retriever_name,
        retriever_device=retriever_device,
    )
    if medrag is None:
        print("WARNING: MedRAG init failed — running without retrieval (bare mode).")

    def _run_one(sample):
        sid = sample["sample_id"]
        result = process_sample(
            sample, qwen, medrag, system_prompt, args.task, args.model,
            k=args.k, max_tokens=args.max_tokens, temperature=args.temperature,
            include_similars=args.include_similars,
        )
        with open(logs_dir / f"{sid}.json", "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        return {
            "sample_id": sid,
            "label": result.get("label"),
            "prediction": result.get("prediction"),
            "mortality_probability": result.get("mortality_probability"),
            "called_retriever": result.get("called_retriever"),
            "error": result.get("error"),
        }

    summary = []
    desc = f"cond_H_rag_{args.task}_{args.dataset}"
    if args.concurrency > 1:
        print(f"Parallel: {args.concurrency} workers", flush=True)
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(_run_one, s) for s in pending]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=desc):
                summary.append(fut.result())
    else:
        for sample in tqdm(pending, desc=desc):
            summary.append(_run_one(sample))

    n_retrieved = sum(1 for s in summary if s.get("called_retriever"))
    n_err = sum(1 for s in summary if s["error"])
    with open(out_dir / "summary.json", "w") as fh:
        json.dump({
            "condition": (f"single_{args.backend}_sim_rag" if args.include_similars
                          else f"H_rag_{args.backend}"),
            "backend": args.backend,
            "include_similars": args.include_similars,
            "model": args.model,
            "task": args.task,
            "dataset": args.dataset,
            "n_samples": len(summary),
            "n_retrieved": n_retrieved,
            "config": vars(args),
            "samples": summary,
        }, fh, indent=2, default=str)

    print(f"\n✓ Done. Wrote {len(summary)} logs to {logs_dir}/")
    print(f"  Retrieved: {n_retrieved}/{len(summary)}   errors: {n_err}")


if __name__ == "__main__":
    main()
