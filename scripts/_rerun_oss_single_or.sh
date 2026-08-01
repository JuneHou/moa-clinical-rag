#!/bin/bash
# Rerun ONLY the abnormal condition: oss-single +RAG, via OpenRouter (gpt-oss-120b),
# same harness/flags as Qwen-single. ARC run was an unstable-endpoint glitch (~50% fallback);
# gate via OpenRouter showed 5%. New dirs (..._or_) so we don't clobber Qwen-single OR the ARC logs.
# MedRAG cell (337 GB each) → run 2 concurrent max (one per GPU).
set -u
cd <repo root>
set -a; source "$KEYS_DIR"/openrouter.sh; set +a
PY=python
H=DAIH/experiments/prediction/run_condition_H_rag.py
M=openai/gpt-oss-120b
run(){  # gpu task ds
  echo "[$(date '+%H:%M:%S')] START oss-single+RAG(OR) $2 $3 on gpu$1"
  CUDA_VISIBLE_DEVICES=$1 $PY $H --backend openrouter --model "$M" \
    --include_similars --force_search --task "$2" --dataset "$3" --concurrency 8 --gpu_id 0 \
    --output_dir DAIH/results/condition_single_oss_sim_rag_or_$2_$3 > /tmp/ossor_$2_$3.log 2>&1
  echo "[$(date '+%H:%M:%S')] DONE  oss-single+RAG(OR) $2 $3 ($(ls DAIH/results/condition_single_oss_sim_rag_or_$2_$3/logs 2>/dev/null|wc -l) logs)"
}
# Pair 1 (2 MedRAG concurrent): the discriminative + weak mortality cells
run 0 mortality   mimic4 &
run 1 mortality   mimic3 &
wait
# Pair 2: readmission cells
run 0 readmission mimic3 &
run 1 readmission mimic4 &
wait
echo "[$(date '+%H:%M:%S')] === oss-single+RAG OpenRouter rerun complete ==="
