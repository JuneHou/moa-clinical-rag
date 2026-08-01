#!/bin/bash
# E1 zero-shot (single + RAG, NO similars) — oss arm, REMAINING cells via OpenRouter (gpt-oss-120b).
# mort·mimic4 and mort·mimic3 oss already done; finish the two readmission cells so E1 oss is complete.
# Retriever pinned to GPU 1 to avoid contending with the local-qwen lane on GPU 0.
set -u
cd <repo root>
set -a; source "$KEYS_DIR"/openrouter.sh; set +a
PY=python
H=DAIH/experiments/prediction/run_condition_H_rag.py
CC=8; GPU=1
stamp(){ date '+%H:%M:%S'; }
run(){  # task  ds
  local task=$1 ds=$2
  local out=DAIH/results/condition_single_oss_rag_nosim_${task}_${ds}
  local log=/tmp/e1_nosim_oss_${task}_${ds}.log
  echo "[$(stamp)] START oss -sim $task $ds -> $out"
  CUDA_VISIBLE_DEVICES=$GPU $PY $H --backend openrouter --model openai/gpt-oss-120b \
    --force_search --task "$task" --dataset "$ds" --concurrency $CC --gpu_id 0 \
    --output_dir "$out" > "$log" 2>&1
  local n=$(ls "$out"/logs 2>/dev/null | wc -l)
  echo "[$(stamp)] DONE  oss -sim $task $ds  ($n logs)"
}
run readmission mimic4
run readmission mimic3
echo "[$(stamp)] === E1 oss-rest arm complete ==="
