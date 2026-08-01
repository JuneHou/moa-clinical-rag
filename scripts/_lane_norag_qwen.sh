#!/bin/bash
# Lane C (OpenRouter, no GPU, no MedRAG): no-RAG multi Qwen ×4. RAG-ablation twin of qwen_multi_sim_rag.
set -u
cd <repo root>
set -a; source "$KEYS_DIR"/openrouter.sh; set +a
PY=python
A=DAIH/experiments/prediction/run_condition_A_oss.py
echo "[$(date '+%H:%M:%S')] === LANE C start: qwen no-RAG multi ×4 ==="
for ds in mimic3 mimic4; do for t in mortality readmission; do
  echo "[$(date '+%H:%M:%S')] START qwen-noRAG-multi $t $ds"
  $PY $A --backend openrouter --no_rag --task "$t" --dataset "$ds" --concurrency 8 --gpu_id 0
  echo "[$(date '+%H:%M:%S')] DONE  qwen-noRAG-multi $t $ds ($(ls DAIH/results/condition_qwen_multi_norag_${t}_${ds}/logs 2>/dev/null|wc -l) logs)"
done; done
echo "[$(date '+%H:%M:%S')] === LANE C complete ==="
