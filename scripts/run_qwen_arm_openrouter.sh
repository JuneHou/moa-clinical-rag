#!/bin/bash
# Qwen arm of the single-vs-multi comparison, via OpenRouter.
#   multi  = A'-but-Qwen  (run_condition_A_oss.py --backend openrouter)
#   single = Qwen single  (run_condition_H_rag.py --backend openrouter --include_similars --force_search)
#
# RUNS CELLS STRICTLY ONE AT A TIME. Each MedRAG process loads the full MedCorp2
# corpus into RAM (~337 GB RSS); this box has ~1007 GB, so 2 concurrent (674 GB) is
# the max and 3 OOMs. We keep ONE MedRAG resident at a time for safety. Generation
# is still parallel WITHIN each cell via OpenRouter (concurrency 8). Resumable
# (skip-if-exists), so re-running continues where it left off.
set -u
cd <repo root>

# Guard: refuse to start if another OpenRouter run is live (would stack 337 GB loads -> OOM).
if pgrep -f "run_condition_.*--backend openrouter" >/dev/null 2>&1; then
  echo "ERROR: an OpenRouter run_condition_* is already running (337 GB MedRAG resident)."
  echo "Stop it first:  pkill -9 -f run_qwen_arm_openrouter.sh; pkill -9 -f 'run_condition_.*--backend openrouter'"
  exit 1
fi

set -a; source "$KEYS_DIR"/openrouter.sh; set +a
PY=python
CC=8                 # OpenRouter concurrent samples per cell (generation parallelism)
GPU=${GPU:-1}        # single GPU hosts the one MedRAG retriever (override: GPU=2 bash ...)

echo "=================================================================="
echo " QWEN ARM (OpenRouter) — 8 cells, ONE AT A TIME on GPU $GPU, concurrency=$CC"
echo " key: ${OPENROUTER_API_KEY:0:12}...   model: qwen/qwen-2.5-7b-instruct"
echo " Each cell: ~15 min MedRAG warmup (337 GB) + parallel generation. ~8 cells."
echo " Watch live:  tail -f /tmp/qarm_*.log"
echo " Progress:    watch -n 15 'for d in DAIH/results/condition_qwen_*_sim_rag_*; do echo \$(ls \$d/logs 2>/dev/null|wc -l) \$(basename \$d); done'"
echo "=================================================================="

stamp(){ date '+%H:%M:%S'; }
run(){   # kind(multi|single) task dataset
  local kind=$1 task=$2 ds=$3 log=/tmp/qarm_$1_$2_$3.log
  echo "[$(stamp)] START $kind $task $ds  -> $log"
  if [ "$kind" = multi ]; then
    CUDA_VISIBLE_DEVICES=$GPU $PY DAIH/experiments/prediction/run_condition_A_oss.py --backend openrouter \
      --task "$task" --dataset "$ds" --concurrency $CC --gpu_id 0 > "$log" 2>&1
    local n=$(ls DAIH/results/condition_qwen_multi_sim_rag_${task}_${ds}/logs 2>/dev/null|wc -l)
  else
    CUDA_VISIBLE_DEVICES=$GPU $PY DAIH/experiments/prediction/run_condition_H_rag.py --backend openrouter \
      --include_similars --force_search --task "$task" --dataset "$ds" --concurrency $CC --gpu_id 0 > "$log" 2>&1
    local n=$(ls DAIH/results/condition_single_qwen_sim_rag_${task}_${ds}/logs 2>/dev/null|wc -l)
  fi
  echo "[$(stamp)] DONE  $kind $task $ds  ($n logs, exit $?)"
}

# Priority order: mortality (discriminative) first, multi+single paired, then readmission.
run multi  mortality   mimic4
run single mortality   mimic4
run multi  mortality   mimic3
run single mortality   mimic3
run multi  readmission mimic3
run single readmission mimic3
run multi  readmission mimic4
run single readmission mimic4

echo "=================================================================="
echo "QWEN ARM DONE — final log counts:"
for c in condition_qwen_multi_sim_rag condition_single_qwen_sim_rag; do
  for t in mortality readmission; do for d in mimic3 mimic4; do
    echo "  $c $t $d: $(ls DAIH/results/${c}_${t}_${d}/logs 2>/dev/null | wc -l) logs"
  done; done
done
