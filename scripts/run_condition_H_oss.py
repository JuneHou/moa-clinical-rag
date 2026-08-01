#!/usr/bin/env python3
"""
Condition H' (BARE) — single-agent, NO retrieval, NO debate.

The whole debate+RAG pipeline stripped to one model call: the agent reads ONLY
the Target patient context and emits the prediction. No analysts, no retriever,
no reused documents. So A' (full debate+RAG) minus H' measures the value of the
ENTIRE pipeline over a plain model call.

Two backends (run both — a small model may behave differently when forced to do
the whole task alone):
  --backend oss   gpt-oss-120b via the ARC OpenAI-compatible API (no GPU)
  --backend qwen  Qwen2.5-7B-Instruct locally via vLLM (single GPU)

NOTE: an earlier version of this script fed the agent Cond A''s reused retrieved
docs — a retrieval confound. That is removed: this is a clean bare single agent.

Usage:
    cd <repo root>

    # gpt-oss (ARC API)
    set -a; source "$KEYS_DIR"/arc_llm_api.sh; set +a
    export ARC_LLM_API_KEY="$API_KEY"
    python DAIH/experiments/run_condition_H_oss.py --backend oss  --task mortality --dataset mimic3
    python DAIH/experiments/run_condition_H_oss.py --backend oss  --task mortality --dataset mimic4

    # Qwen2.5-7B (local GPU)
    python DAIH/experiments/run_condition_H_oss.py --backend qwen --task mortality --dataset mimic3 --gpu_id 0
    python DAIH/experiments/run_condition_H_oss.py --backend qwen --task mortality --dataset mimic4 --gpu_id 0

    # Smoke test: add --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict

# vLLM 0.11 (v1 engine) launches its engine core as a subprocess; the default
# start method is "fork", which crashes with "Cannot re-initialize CUDA in forked
# subprocess". Force "spawn" BEFORE vllm is imported (lazy, only for --backend qwen).
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(os.environ.get("MOA_ROOT") or next(
    p for p in Path(__file__).resolve().parents if (p / "config").is_dir()))
AGENTS_DIR = REPO_ROOT / "src" / "agents"
MANIFEST_DIR = Path(os.environ.get("MOA_MANIFEST_DIR", REPO_ROOT / "manifests"))
DATASETS_DIR = REPO_ROOT / "src" / "datasets"

sys.path.insert(0, str(AGENTS_DIR))
sys.path.insert(0, str(DATASETS_DIR))
sys.path.insert(0, str(Path(__file__).parent))  # arc_client, task_config

from gpt_utils import extract_probabilities  # noqa: E402
import task_config  # noqa: E402

DEFAULT_QWEN = "Qwen/Qwen2.5-7B-Instruct"


def build_bare_prompt(
    system_prompt: str, target_context: str, pos_line: str, neg_line: str
) -> str:
    """Single-agent prompt: the Target patient only — no retrieval, no analysts."""
    reminder = (
        f"{pos_line}: X.XX (0.00 to 1.00)\n"
        f"{neg_line}: X.XX (0.00 to 1.00)\n\n"
        "Note: The two probabilities MUST sum to exactly 1.00"
    )
    return f"""{system_prompt}

## Target Patient:
{target_context}

Provide your final assessment with:

{reminder}"""


def process_sample(
    sample: Dict[str, Any],
    generate: Callable[[str], str],
    backend: str,
    model: str,
    system_prompt: str,
    pos_line: str,
    neg_line: str,
) -> Dict[str, Any]:
    result = {
        "sample_id": sample["sample_id"],
        "label": int(sample["label"]),
        "backend": backend,
        "model": model,
        "single_agent_output": None,
        "mortality_probability": None,
        "survival_probability": None,
        "prediction": None,
        "error": None,
    }
    try:
        prompt = build_bare_prompt(system_prompt, sample["patient_context"], pos_line, neg_line)
        response = generate(prompt)
        result["single_agent_output"] = response
        probs = extract_probabilities(response)
        result["mortality_probability"] = probs["mortality_probability"]
        result["survival_probability"] = probs["survival_probability"]
        result["prediction"] = probs["prediction"]
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"

    # Same fallback policy as A'/B'/D': parse failure -> opposite of label.
    if result["prediction"] is None:
        result["prediction"] = 1 - int(sample["label"])
        result["mortality_probability"] = 1.0 if result["prediction"] == 1 else 0.0
        result["survival_probability"] = 1.0 - result["mortality_probability"]
    return result


def main():
    p = argparse.ArgumentParser(
        description="Condition H' (bare) — single-agent, no retrieval, no debate"
    )
    p.add_argument("--task", type=str, default="mortality", choices=task_config.VALID_TASKS)
    p.add_argument("--dataset", type=str, default="mimic3", choices=task_config.VALID_DATASETS)
    p.add_argument("--backend", type=str, default="oss", choices=["oss", "qwen"],
                   help="oss = gpt-oss-120b via ARC API; qwen = Qwen2.5-7B local vLLM")
    p.add_argument("--model", type=str, default=None,
                   help="Override model id (default: gpt-oss-120b for oss, Qwen2.5-7B for qwen)")
    p.add_argument("--full_data", type=str, default=None,
                   help="Manifest parquet (default: KARE/gpt/manifests/fullset_{task}_{dataset}.parquet)")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Output dir (default: DAIH/results/condition_H_bare_{backend}_{task}_{dataset})")
    p.add_argument("--gpu_id", type=str, default="0", help="CUDA device for qwen backend")
    p.add_argument("--rpm", type=int, default=30)
    p.add_argument("--rph", type=int, default=1000)
    p.add_argument("--rp3h", type=int, default=3000)
    p.add_argument("--max_tokens", type=int, default=32768)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most N samples (smoke test). Skips already-done.")
    args = p.parse_args()

    if args.full_data is None:
        args.full_data = str(MANIFEST_DIR
                             / f"fullset_{args.task}_{args.dataset}.parquet")
    if args.output_dir is None:
        args.output_dir = str(REPO_ROOT / "DAIH" / "results"
                              / f"condition_H_bare_{args.backend}_{args.task}_{args.dataset}")

    cfg = task_config.get_task(args.task)
    system_prompt = cfg["single_agent"]
    pos_line, neg_line = task_config.PROB_LINES[args.task]

    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # --- backend setup: a uniform generate(prompt) -> str ---
    if args.backend == "oss":
        from arc_client import ARCClient, DEFAULT_MODEL
        model = args.model or DEFAULT_MODEL
        arc = ARCClient(model=model, rpm=args.rpm, rph=args.rph, rp3h=args.rp3h)
        generate = lambda prompt: arc.generate(
            prompt, max_tokens=args.max_tokens, temperature=args.temperature)
        n_calls = lambda: arc.n_calls
    else:  # qwen — local vLLM (lazy import so the oss path never loads vllm)
        from run_condition_D import QwenIntegrator
        model = args.model or DEFAULT_QWEN
        qwen = QwenIntegrator(model_name=model, gpu_id=args.gpu_id)
        _calls = {"n": 0}
        def generate(prompt):
            _calls["n"] += 1
            return qwen(prompt, max_tokens=args.max_tokens, temperature=args.temperature)
        n_calls = lambda: _calls["n"]

    print("=" * 80)
    print("CONDITION H' (BARE) — single-agent, NO retrieval, NO debate")
    print(f"Backend:       {args.backend}")
    print(f"Model:         {model}")
    print(f"Task/dataset:  {args.task} / {args.dataset}")
    print(f"Output:        {out_dir}")
    print(f"Manifest:      {args.full_data}")
    print("=" * 80, flush=True)

    samples_df = pd.read_parquet(args.full_data)
    pending = []
    for _, row in samples_df.iterrows():
        sid = row["sample_id"]
        if (logs_dir / f"{sid}.json").exists():
            continue
        pending.append(row.to_dict())
    print(f"Pending: {len(pending)} / {len(samples_df)} (rest already done)")

    if args.limit is not None:
        pending = pending[: args.limit]
        print(f"--limit={args.limit}; will process {len(pending)}")

    if not pending:
        print("Nothing to do.")
        return

    summary = []
    for sample in tqdm(pending, desc=f"cond_H_bare_{args.backend}_{args.task}_{args.dataset}"):
        sid = sample["sample_id"]
        result = process_sample(
            sample, generate, args.backend, model, system_prompt, pos_line, neg_line
        )
        with open(logs_dir / f"{sid}.json", "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        summary.append({
            "sample_id": sid,
            "label": result.get("label"),
            "prediction": result.get("prediction"),
            "mortality_probability": result.get("mortality_probability"),
            "error": result.get("error"),
        })

    with open(out_dir / "summary.json", "w") as fh:
        json.dump({
            "condition": "H_prime_bare",
            "backend": args.backend,
            "model": model,
            "task": args.task,
            "dataset": args.dataset,
            "n_samples": len(summary),
            "n_calls": n_calls(),
            "config": vars(args),
            "samples": summary,
        }, fh, indent=2, default=str)

    n_err = sum(1 for s in summary if s["error"])
    print(f"\n✓ Done. Wrote {len(summary)} per-sample logs to {logs_dir}/")
    print(f"  Total calls: {n_calls()}   errors: {n_err}")


if __name__ == "__main__":
    main()
