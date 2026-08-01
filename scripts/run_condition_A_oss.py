#!/usr/bin/env python3
"""
Condition A' (oss-120b) — all-oss factorial cell for the DAIH transferability test.

Mirrors KARE/gpt/src/run_condition_A.py byte-for-byte EXCEPT the LLM client:
swaps GPTClient -> ARCClient (gpt-oss-120b via VT ARC). Same prompts, same
retrieval, same parsing, same fallback policy — so any difference vs the
existing GPT-4o Condition A results is attributable to the model substitution.

Per-patient JSON outputs land under DAIH/results/condition_A_oss/logs/ in the
same shape as KARE/gpt/results_bias/condition_A_gpt_4o/logs/ so Condition D'
can reuse them via the existing cache-loading pattern.

Usage:
    set -a; source "$KEYS_DIR"/arc_llm_api.sh; set +a
    export ARC_LLM_API_KEY="$API_KEY"
    cd <repo root>

    # Smoke test (first 5 patients only)
    python DAIH/experiments/run_condition_A_oss.py --limit 5

    # Full n=100 stratified manifest
    python DAIH/experiments/run_condition_A_oss.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from tqdm import tqdm

# Repo paths
REPO_ROOT = Path(os.environ.get("MOA_ROOT") or next(
    p for p in Path(__file__).resolve().parents if (p / "config").is_dir()))
AGENTS_DIR = REPO_ROOT / "src" / "agents"
MANIFEST_DIR = Path(os.environ.get("MOA_MANIFEST_DIR", REPO_ROOT / "manifests"))
DATASETS_DIR = REPO_ROOT / "src" / "datasets"

# Make KARE-side modules importable (kare_data_adapter, gpt_utils, run_condition_A)
sys.path.insert(0, str(AGENTS_DIR))
sys.path.insert(0, str(DATASETS_DIR))
sys.path.insert(0, str(Path(__file__).parent))  # arc_client

# Defer heavy imports until after path setup
import gpt_utils  # noqa: E402 — for AGENT_PROMPTS monkey-patch
from arc_client import ARCClient, DEFAULT_MODEL  # noqa: E402
from openrouter_client import OpenRouterClient  # noqa: E402
from gpt_utils import initialize_medrag  # noqa: E402
import run_condition_A  # noqa: E402 — patch retrieve_documents with a lock for parallel runs
from run_condition_A import process_sample_condition_a  # noqa: E402
import task_config  # noqa: E402 — per-task integrator prompts + naming

# vLLM (only loaded for --backend qwen) must use spawn; set before any vllm import.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

DEFAULT_QWEN = "Qwen/Qwen2.5-7B-Instruct"


class QwenClient:
    """Adapter: wrap the local Qwen vLLM model in the same .generate() interface as
    ARCClient, so A''s pipeline (run_condition_A.process_sample_condition_a, which calls
    gpt_client.generate(prompt, max_tokens, temperature) uniformly for analysts +
    forced-search integrator) runs on Qwen with byte-identical structure/prompts.
    This IS the "A' but Qwen" multi-agent (Qwen analysts that retrieve + biased Qwen
    integrator + RAG)."""
    def __init__(self, model_name: str, gpu_id: str):
        from run_condition_D import QwenIntegrator  # lazy: only load vLLM for this backend
        self._q = QwenIntegrator(model_name=model_name, gpu_id=gpu_id)
        self.n_calls = 0

    def generate(self, prompt: str, max_tokens: int = 32768, temperature: float = 0.7) -> str:
        self.n_calls += 1
        return self._q(prompt, max_tokens=max_tokens, temperature=temperature)


# The forced-<search> integrator prompts (per task) live in task_config.py.
# gpt-oss-120b emits the <search> tag only ~5% of the time vs GPT-4o ~86%
# (n=100 measurement), so the integrator prompt forces exactly one retrieval
# call to keep the same RAG pipeline the GPT-4o factorial exercised. For
# task="mortality" the prompt is byte-identical to the original.


def main():
    p = argparse.ArgumentParser(description="Condition A' — all gpt-oss-120b via ARC")
    p.add_argument("--task", type=str, default="mortality", choices=task_config.VALID_TASKS)
    p.add_argument("--dataset", type=str, default="mimic3", choices=task_config.VALID_DATASETS)
    p.add_argument("--full_data", type=str, default=None,
                   help="Manifest parquet (default: KARE/gpt/manifests/fullset_{task}_{dataset}.parquet)")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Output dir (default: DAIH/results/condition_A_oss_{task}_{dataset})")
    p.add_argument("--backend", type=str, default="oss", choices=["oss", "qwen", "openrouter"],
                   help="oss = gpt-oss-120b via ARC API (Cond A'); qwen = local Qwen2.5-7B via "
                        "vLLM; openrouter = Qwen2.5-7B via OpenRouter API (parallel, no local GPU "
                        "for generation) — both qwen/openrouter are the 'A' but Qwen' multi-agent")
    p.add_argument("--model", type=str, default=None,
                   help="default: gpt-oss-120b (oss), Qwen2.5-7B (qwen), qwen/qwen-2.5-7b-instruct (openrouter)")
    p.add_argument("--concurrency", type=int, default=1,
                   help="parallel samples (openrouter backend only; e.g. 16). Retrieval is locked.")
    p.add_argument("--provider", type=str, default=None,
                   help="OpenRouter provider slug(s) to pin, comma-separated (consistency)")
    p.add_argument("--api_key", type=str, default=None, help="override API key from env")
    p.add_argument("--no_rag", action="store_true",
                   help="No-RAG ablation: analysts retrieve nothing, integrator uses the "
                        "no-search prompt (single turn). Skips MedRAG init (no 337 GB load). "
                        "Output dir gets a _norag suffix. The clean no-RAG twin of this pipeline.")
    p.add_argument("--k", type=int, default=8, help="MedRAG snippets per retrieval")
    p.add_argument("--corpus_name", type=str, default="MedCorp2")
    p.add_argument("--retriever_name", type=str, default="MedCPT")
    p.add_argument("--retriever_device", type=str, default=None,
                   help="MedRAG retriever device (default: cuda:0; cuda:0 when CUDA_VISIBLE_DEVICES set)")
    p.add_argument("--gpu_id", type=str, default="0", help="CUDA device for qwen backend")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most N samples (smoke test). Skips already-done.")
    p.add_argument("--rpm", type=int, default=30)
    p.add_argument("--rph", type=int, default=1000)
    p.add_argument("--rp3h", type=int, default=3000)

    args = p.parse_args()

    # Fill task/dataset-derived defaults.
    if args.model is None:
        args.model = {"oss": DEFAULT_MODEL, "qwen": DEFAULT_QWEN,
                      "openrouter": "qwen/qwen-2.5-7b-instruct"}[args.backend]
    if args.full_data is None:
        args.full_data = str(MANIFEST_DIR
                             / f"fullset_{args.task}_{args.dataset}.parquet")
    if args.output_dir is None:
        # oss -> A' (existing convention); qwen/openrouter -> the A'-but-Qwen multi-agent
        # (same scientific condition regardless of how Qwen generation is hosted).
        if args.backend == "oss":
            cond = "condition_A_oss_norag" if args.no_rag else "condition_A_oss"
        else:
            cond = "condition_qwen_multi_norag" if args.no_rag else "condition_qwen_multi_sim_rag"
        args.output_dir = str(REPO_ROOT / "DAIH" / "results"
                              / f"{cond}_{args.task}_{args.dataset}")
    if args.retriever_device is None:
        args.retriever_device = "cuda:0" if "CUDA_VISIBLE_DEVICES" in os.environ else f"cuda:{args.gpu_id}"

    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    _title = ("CONDITION A' — all-oss multi-agent" if args.backend == "oss"
              else "A'-but-Qwen — all-Qwen multi-agent (similars + RAG)")
    print(f"{_title}  (backend={args.backend}, model={args.model})")
    print(f"Task/dataset: {args.task} / {args.dataset}")
    print(f"Output:  {out_dir}")
    print(f"Manifest: {args.full_data}")
    print("=" * 80, flush=True)

    # Point the shared AGENT_PROMPTS integrator entries at this task's prompts.
    # Mutating the dict (not replacing it) flips the prompt at runtime without
    # touching the GPT-4o baseline code; for mortality the text is unchanged.
    task_config.apply_task_to_gpt_utils(args.task, gpt_utils)
    print(f"[oss patch] Forced-search integrator prompt activated for task={args.task}.", flush=True)

    # Load samples (same as run_condition_A.py)
    print(f"\nLoading samples from {args.full_data}...", flush=True)
    samples_df = pd.read_parquet(args.full_data)
    print(f"Loaded {len(samples_df)} samples")

    # Skip samples already done (resume support)
    pending = []
    for _, row in samples_df.iterrows():
        sid = row["sample_id"]
        if (logs_dir / f"{sid}.json").exists():
            continue
        pending.append(row.to_dict())
    if args.num_shards > 1:
        pending = pending[args.shard :: args.num_shards]
    print(f"Pending: {len(pending)} (skipping already done)"
          + (f"  (shard {args.shard}/{args.num_shards})" if args.num_shards > 1 else ""))

    if args.limit is not None:
        pending = pending[: args.limit]
        print(f"--limit={args.limit}; will process {len(pending)} samples")

    if not pending:
        print("Nothing to do.")
        return

    # Init generation client. oss -> ARC API; qwen -> local vLLM; openrouter -> hosted
    # Qwen via OpenRouter (parallelizable, no local GPU for generation).
    if args.backend == "oss":
        client = ARCClient(
            model=args.model, rpm=args.rpm, rph=args.rph, rp3h=args.rp3h,
        )
    elif args.backend == "openrouter":
        provider = None
        if args.provider:
            provider = {"order": [s.strip() for s in args.provider.split(",")], "allow_fallbacks": False}
        client = OpenRouterClient(api_key=args.api_key, model=args.model, provider=provider)
    else:
        print(f"Initializing Qwen: {args.model} on cuda:{args.gpu_id}")
        client = QwenClient(model_name=args.model, gpu_id=args.gpu_id)
    if args.no_rag:
        print("[no_rag] Skipping MedRAG init — analysts retrieve nothing, integrator no-search.",
              flush=True)
        medrag = None
    else:
        medrag = initialize_medrag(
            corpus_name=args.corpus_name,
            retriever_name=args.retriever_name,
            retriever_device=args.retriever_device,
        )
        if medrag is None:
            print("ERROR: MedRAG initialization failed. Aborting.", file=sys.stderr)
            sys.exit(1)

    # When running many samples concurrently (openrouter), MedRAG retrieval must be
    # serialized — patch the module-global retrieve_documents that run_condition_A
    # calls so all threads share one lock. Generation (OpenRouter) stays parallel.
    if args.concurrency > 1:
        _med_lock = threading.Lock()
        _orig_retrieve = run_condition_A.retrieve_documents
        def _locked_retrieve(*a, **k):
            with _med_lock:
                return _orig_retrieve(*a, **k)
        run_condition_A.retrieve_documents = _locked_retrieve

    def _run_one(sample):
        sid = sample["sample_id"]
        try:
            result = process_sample_condition_a(sample, client, medrag, k=args.k, task=args.task,
                                                use_rag=not args.no_rag)
        except Exception as e:
            print(f"[FATAL] {sid}: {type(e).__name__}: {e}", flush=True)
            result = {
                "sample_id": sid,
                "label": int(sample["label"]),
                "error": f"{type(e).__name__}: {e}",
                "prediction": 1 - int(sample["label"]),  # match existing fallback
            }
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

    # Per-sample loop — sequential (default) or thread-pooled (concurrency>1).
    summary = []
    if args.concurrency > 1:
        print(f"Parallel: {args.concurrency} workers", flush=True)
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(_run_one, s) for s in pending]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="cond_A_oss"):
                summary.append(fut.result())
    else:
        for sample in tqdm(pending, desc="cond_A_oss"):
            summary.append(_run_one(sample))

    # Save run-level summary
    with open(out_dir / "summary.json", "w") as fh:
        json.dump({
            "backend": args.backend,
            "model": args.model,
            "n_samples": len(summary),
            "n_calls": client.n_calls,
            "config": vars(args),
            "samples": summary,
        }, fh, indent=2, default=str)

    print(f"\n✓ Done. Wrote {len(summary)} per-sample logs to {logs_dir}/")
    print(f"  Total generation calls: {client.n_calls}")


if __name__ == "__main__":
    main()
