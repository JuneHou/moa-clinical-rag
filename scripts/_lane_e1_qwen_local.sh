#!/bin/bash
# E1 zero-shot (single + RAG, NO similars) — qwen arm on LOCAL vLLM (Qwen/Qwen2.5-7B-Instruct).
# Platform (local vs OpenRouter) is NOT treated as a confound per user; we keep the completed
# OpenRouter qwen mort·mimic4 zero-shot dir and only run the cells still missing, on local.
# Output dirs match the existing OpenRouter nosim naming so the E1 table stays uniform:
#   condition_single_qwen_rag_nosim_{task}_{ds}
# vLLM + MedCPT retriever share the one visible GPU (cuda:0). MedRAG ~337 GB RSS — serial cells.
set -u
cd <repo root>
PY=python
H=DAIH/experiments/prediction/run_condition_H_rag.py
GPU=0
stamp(){ date '+%H:%M:%S'; }
run(){  # task  ds
  local task=$1 ds=$2
  local out=DAIH/results/condition_single_qwen_rag_nosim_${task}_${ds}
  local log=/tmp/e1_qwenlocal_${task}_${ds}.log
  echo "[$(stamp)] START qwen-local -sim $task $ds -> $out"
  CUDA_VISIBLE_DEVICES=$GPU $PY $H --backend qwen \
    --force_search --task "$task" --dataset "$ds" --gpu_id 0 \
    --output_dir "$out" > "$log" 2>&1
  local n=$(ls "$out"/logs 2>/dev/null | wc -l)
  echo "[$(stamp)] DONE  qwen-local -sim $task $ds  ($n logs)"
}
# mort·mimic4 zero-shot qwen already complete on OpenRouter (987 logs) — skip. Run the rest local.
run mortality   mimic3
run readmission mimic4
run readmission mimic3
echo "[$(stamp)] === E1 qwen-local arm complete ==="
