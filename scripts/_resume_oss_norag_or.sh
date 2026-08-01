#!/bin/bash
# Resume the oss multi-agent NO-RAG cells via OpenRouter (gpt-oss-120b) instead of
# the slow ARC endpoint. no_rag => no MedRAG/no GPU, pure API => safe to parallelize.
# Resumes by skipping already-done sample_ids; writes into the SAME ARC dirs so the
# partial mortality_mimic3 / readmission_mimic3 work is reused.
# Pass cells as args, e.g.:  _resume_oss_norag_or.sh "mortality mimic4" "readmission mimic4"
set -u
cd <repo root>
set -a; source "$KEYS_DIR"/openrouter.sh; set +a
PY=python
A=DAIH/experiments/prediction/run_condition_A_oss.py
M=openai/gpt-oss-120b
CONC=20

run(){  # "task ds"
  set -- $1
  local task=$1 ds=$2
  local out=DAIH/results/condition_A_oss_norag_${task}_${ds}
  echo "[$(date '+%H:%M:%S')] START oss-multi-noRAG(OR) $task $ds"
  $PY $A --backend openrouter --model "$M" --no_rag \
    --task "$task" --dataset "$ds" --concurrency $CONC \
    --output_dir "$out" > /tmp/ossnorag_or_${task}_${ds}.log 2>&1
  echo "[$(date '+%H:%M:%S')] DONE  oss-multi-noRAG(OR) $task $ds ($(ls $out/logs 2>/dev/null|wc -l) logs)"
}

for cell in "$@"; do run "$cell" & done
wait
echo "[$(date '+%H:%M:%S')] === oss multi no-RAG OpenRouter resume complete ==="
