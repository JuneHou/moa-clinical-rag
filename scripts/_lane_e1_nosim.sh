#!/bin/bash
# E1 — similar-patient MAIN-EFFECT ablation: single agent + RAG, **NO similars** (the -similars arm).
# Pairs with the existing +similars dirs:
#   +sim oss : condition_single_oss_sim_rag_or_{t}_{ds}     (OpenRouter gpt-oss-120b, --include_similars --force_search)
#   +sim qwen: condition_single_qwen_sim_rag_{t}_{ds}        (OpenRouter qwen-2.5-7b,  --include_similars --force_search)
# Here we DROP only --include_similars; keep --force_search so RAG stays ON. One variable changes: similars.
# Explicit --output_dir (the auto-namer would call the oss-via-openrouter dir "H_rag_qwen" — wrong).
# Serial cells (one MedRAG ~337 GB RSS at a time). Resumable (skip-if-exists). LLM via OpenRouter.
set -u
cd <repo root>
if pgrep -f "run_condition_.*--backend openrouter" >/dev/null 2>&1; then
  echo "ERROR: an OpenRouter run_condition_* is already live (337 GB MedRAG resident). Stop it first."; exit 1
fi
set -a; source "$KEYS_DIR"/openrouter.sh; set +a
PY=python
H=DAIH/experiments/prediction/run_condition_H_rag.py
CC=8; GPU=0
stamp(){ date '+%H:%M:%S'; }
run(){  # model_tok  openrouter_model  task  ds
  local mtok=$1 model=$2 task=$3 ds=$4
  local out=DAIH/results/condition_single_${mtok}_rag_nosim_${task}_${ds}
  local log=/tmp/e1_nosim_${mtok}_${task}_${ds}.log
  echo "[$(stamp)] START -sim $mtok $task $ds -> $out"
  CUDA_VISIBLE_DEVICES=$GPU $PY $H --backend openrouter --model "$model" \
    --force_search --task "$task" --dataset "$ds" --concurrency $CC --gpu_id 0 \
    --output_dir "$out" > "$log" 2>&1
  local n=$(ls "$out"/logs 2>/dev/null | wc -l)
  echo "[$(stamp)] DONE  -sim $mtok $task $ds  ($n logs)"
}
# Discriminative cell first, then the rest.
for cell in "mortality mimic4" "mortality mimic3" "readmission mimic4" "readmission mimic3"; do
  set -- $cell; task=$1; ds=$2
  run oss  openai/gpt-oss-120b       "$task" "$ds"
  run qwen qwen/qwen-2.5-7b-instruct "$task" "$ds"
done
echo "[$(stamp)] === E1 -similars arm complete ==="
