#!/usr/bin/env python3
"""
Condition G-biased — all-Qwen 3-agent with DAIH biased analyst prompts (CoT, no retrieval).

Purpose: clean topology comparison against H' bare Qwen. Both use the same model
(Qwen2.5-7B) and the same DAIH prompt style; only topology differs (3-agent vs 1-agent).

Pipeline (3 Qwen calls per sample):
  1. Qwen as MORTALITY_RISK_ASSESSOR (target + positive similar patient)
  2. Qwen as PROTECTIVE_FACTOR_ANALYST (target + negative similar patient)
  3. Qwen integrator with both analyst outputs

Contrast with run_condition_G.py which reused KARE-format Qwen logs (unbiased,
similarity-comparison format). This script uses the DAIH biased prompts so the
analyst design matches conditions A'/D'.

Usage:
    cd <repo root>
    CUDA_VISIBLE_DEVICES=0 python DAIH/experiments/run_condition_G_biased.py \
        --task mortality --dataset mimic3 --gpu_id 0

    # 4-GPU parallel:
    bash DAIH/experiments/run_G_biased_4gpu.sh
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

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
sys.path.insert(0, str(Path(__file__).parent))

from gpt_utils import AGENT_PROMPTS, extract_probabilities  # noqa: E402
import task_config  # noqa: E402

DEFAULT_QWEN = "Qwen/Qwen2.5-7B-Instruct"


def run_analyst(qwen, role: str, target_context: str, similar_context: str,
                max_tokens: int = 8192, temperature: float = 0.7,
                task: str = "mortality") -> str:
    system_prompt = AGENT_PROMPTS[role]
    outcome = "readmission risk assessment" if task == "readmission" else "mortality risk assessment"
    prompt = f"""{system_prompt}

## Target Patient:
{target_context}

## Similar Patient:
{similar_context}

Provide your clinical analysis and {outcome}:"""
    return qwen(prompt, max_tokens=max_tokens, temperature=temperature)


def run_integrator(qwen, system_prompt: str, target_context: str,
                   analyst1_output: str, analyst2_output: str,
                   task: str, max_tokens: int = 32768, temperature: float = 0.7) -> str:
    if task == "readmission":
        pos_label  = "Readmission=1 (readmitted within 15 days)"
        neg_label  = "No-Readmission=0 (not readmitted)"
        outcome_lines = "READMISSION PROBABILITY: X.XX (0.00 to 1.00)\nNO-READMISSION PROBABILITY: X.XX (0.00 to 1.00)"
    else:
        pos_label  = "Mortality=1 (positive class)"
        neg_label  = "Survival=0 (negative class)"
        outcome_lines = "MORTALITY PROBABILITY: X.XX (0.00 to 1.00)\nSURVIVAL PROBABILITY: X.XX (0.00 to 1.00)"

    history_text = f"""## Previous Analysis:

### Similar Case with {pos_label} Analysis:
{analyst1_output}

### Similar Case with {neg_label} Analysis:
{analyst2_output}

**Note:** The above analyses were conducted without knowledge of outcomes. Use these pattern comparisons to inform your assessment."""

    prompt = f"""{system_prompt}

## Target Patient:
{target_context}

{history_text}

Provide your final assessment with:

{outcome_lines}

Note: The two probabilities MUST sum to exactly 1.00"""
    return qwen(prompt, max_tokens=max_tokens, temperature=temperature)


def process_sample(sample: Dict[str, Any], qwen, system_prompt: str, task: str,
                   model: str, temperature: float = 0.7) -> Dict[str, Any]:
    sid = sample["sample_id"]
    result = {
        "sample_id": sid,
        "label": int(sample["label"]),
        "model": model,
        "analyst1_output": None,
        "analyst2_output": None,
        "integrator_output": None,
        "mortality_probability": None,
        "survival_probability": None,
        "prediction": None,
        "error": None,
    }
    try:
        target_context = sample["patient_context"]
        positive_similar = sample["positive_similars"]
        negative_similar = sample["negative_similars"]

        result["analyst1_output"] = run_analyst(
            qwen, "mortality_risk_assessor", target_context, positive_similar,
            temperature=temperature, task=task,
        )
        result["analyst2_output"] = run_analyst(
            qwen, "protective_factor_analyst", target_context, negative_similar,
            temperature=temperature, task=task,
        )
        integrator_out = run_integrator(
            qwen, system_prompt, target_context,
            result["analyst1_output"], result["analyst2_output"],
            task=task, temperature=temperature,
        )
        result["integrator_output"] = integrator_out

        probs = extract_probabilities(integrator_out)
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
        description="Condition G-biased — all-Qwen, DAIH biased analyst prompts, CoT"
    )
    p.add_argument("--task", type=str, default="mortality", choices=task_config.VALID_TASKS)
    p.add_argument("--dataset", type=str, default="mimic3", choices=task_config.VALID_DATASETS)
    p.add_argument("--model", type=str, default=DEFAULT_QWEN)
    p.add_argument("--full_data", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if args.full_data is None:
        args.full_data = str(MANIFEST_DIR
                             / f"fullset_{args.task}_{args.dataset}.parquet")
    if args.output_dir is None:
        args.output_dir = str(REPO_ROOT / "DAIH" / "results"
                              / f"condition_G_biased_qwen_{args.task}_{args.dataset}")

    cfg = task_config.get_task(args.task)
    integrator_system_prompt = cfg["integrator_no_search"]

    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CONDITION G-biased — all-Qwen, DAIH biased prompts, CoT (no retrieval)")
    print(f"Model:         {args.model}")
    print(f"Task/dataset:  {args.task} / {args.dataset}")
    print(f"Output:        {out_dir}")
    if args.num_shards > 1:
        print(f"Shard:         {args.shard + 1} / {args.num_shards}  (GPU {args.gpu_id})")
    print("=" * 80, flush=True)

    samples_df = pd.read_parquet(args.full_data)
    pending = []
    for _, row in samples_df.iterrows():
        sid = row["sample_id"]
        if (logs_dir / f"{sid}.json").exists():
            continue
        pending.append(row.to_dict())

    if args.num_shards > 1:
        pending = pending[args.shard :: args.num_shards]

    if args.limit is not None:
        pending = pending[:args.limit]

    print(f"Pending: {len(pending)}" +
          (f"  (shard {args.shard}/{args.num_shards})" if args.num_shards > 1 else ""))

    if not pending:
        print("Nothing to do.")
        return

    from run_condition_D import QwenIntegrator  # noqa: E402
    print(f"Initializing Qwen: {args.model} on cuda:{args.gpu_id}")
    qwen = QwenIntegrator(model_name=args.model, gpu_id=args.gpu_id)

    for sample in tqdm(pending, desc=f"G_biased_{args.task}_{args.dataset}"):
        sid = sample["sample_id"]
        result = process_sample(sample, qwen, integrator_system_prompt,
                                args.task, args.model, args.temperature)
        with open(logs_dir / f"{sid}.json", "w") as fh:
            json.dump(result, fh, indent=2, default=str)

    n_done = len(list(logs_dir.glob("*.json")))
    print(f"\nDone. Total logs in dir: {n_done}")


if __name__ == "__main__":
    main()
