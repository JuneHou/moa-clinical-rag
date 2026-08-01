#!/bin/bash
# Lane A (ARC, no GPU, no MedRAG): bare oss ×3 first (matrix-critical), then oss no-RAG multi ×4
# (RAG-ablation twin of A'). ARC is rate-limited (30/min) so all run sequentially in one lane.
set -u
cd <repo root>
set -a; source "$KEYS_DIR"/arc_llm_api.sh; set +a
export ARC_LLM_API_KEY="$API_KEY"
PY=python
HB=DAIH/experiments/prediction/run_condition_H_oss.py
A=DAIH/experiments/prediction/run_condition_A_oss.py

echo "[$(date '+%H:%M:%S')] === LANE A start: bare oss ×3, then oss no-RAG ×4 ==="
for cell in "mortality mimic4" "readmission mimic3" "readmission mimic4"; do
  set -- $cell
  echo "[$(date '+%H:%M:%S')] START bare-oss $1 $2"
  $PY $HB --backend oss --task "$1" --dataset "$2"
  echo "[$(date '+%H:%M:%S')] DONE  bare-oss $1 $2 ($(ls DAIH/results/condition_H_bare_oss_$1_$2/logs 2>/dev/null|wc -l) logs)"
done

for ds in mimic3 mimic4; do for t in mortality readmission; do
  echo "[$(date '+%H:%M:%S')] START oss-noRAG-multi $t $ds"
  $PY $A --backend oss --no_rag --task "$t" --dataset "$ds"
  echo "[$(date '+%H:%M:%S')] DONE  oss-noRAG-multi $t $ds ($(ls DAIH/results/condition_A_oss_norag_${t}_${ds}/logs 2>/dev/null|wc -l) logs)"
done; done
echo "[$(date '+%H:%M:%S')] === LANE A complete ==="
