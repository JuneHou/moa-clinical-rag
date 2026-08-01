#!/bin/bash
# Run Condition G-RAG (all-Qwen 3-agent WITH retrieval) on full mimic3 across 4 GPUs.
# Analyst outputs and retrieved docs are loaded from cached RAG debate logs — no live MedRAG.
# Usage: bash DAIH/experiments/prediction/run_G_rag_4gpu.sh
set -e
cd <repo root>

PY=python
MANIFEST=KARE/gpt/manifests/fullset_mortality_mimic3.parquet
RAG_LOGS=KARE/results/rag_mor_Qwen_Qwen2.5_7B_Instruct_int__data_wang_junh_githubs_Debate_KARE_searchr1_checkpoints_searchr1_binary_single_agent_step100_MedCPT_8_8/debate_logs
OUT=DAIH/results/condition_G_rag_fullset_mimic3

echo "Launching 4 shards (G-RAG)..."
CUDA_VISIBLE_DEVICES=0 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $RAG_LOGS --output_dir $OUT --gpu_id 0 --shard 0 --num_shards 4 > /tmp/G_rag_s0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $RAG_LOGS --output_dir $OUT --gpu_id 1 --shard 1 --num_shards 4 > /tmp/G_rag_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $RAG_LOGS --output_dir $OUT --gpu_id 2 --shard 2 --num_shards 4 > /tmp/G_rag_s2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $RAG_LOGS --output_dir $OUT --gpu_id 3 --shard 3 --num_shards 4 > /tmp/G_rag_s3.log 2>&1 &

echo "Monitor: watch -n 5 'ls $OUT/logs/ 2>/dev/null | wc -l'"
echo "         tail -n 2 /tmp/G_rag_s{0,1,2,3}.log"
wait
echo "ALL DONE. Total logs: $(ls $OUT/logs/ | wc -l)"
