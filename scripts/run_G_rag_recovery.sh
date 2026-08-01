#!/bin/bash
# G-RAG recovery: run missing shards 1 & 3 on currently free GPUs 0 & 2.
# Usage: bash DAIH/experiments/prediction/run_G_rag_recovery.sh
set -e
cd <repo root>

PY=python
MANIFEST=KARE/gpt/manifests/fullset_mortality_mimic3.parquet
RAG_LOGS=KARE/results/rag_mor_Qwen_Qwen2.5_7B_Instruct_int__data_wang_junh_githubs_Debate_KARE_searchr1_checkpoints_searchr1_binary_single_agent_step100_MedCPT_8_8/debate_logs
OUT=DAIH/results/condition_G_rag_fullset_mimic3

echo "Running shards 1 & 3 on GPUs 0 & 2..."
CUDA_VISIBLE_DEVICES=0 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $RAG_LOGS --output_dir $OUT --gpu_id 0 --shard 1 --num_shards 4 > /tmp/G_rag_r1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $RAG_LOGS --output_dir $OUT --gpu_id 2 --shard 3 --num_shards 4 > /tmp/G_rag_r3.log 2>&1 &

echo "Monitor: watch -n 5 'ls $OUT/logs/ 2>/dev/null | wc -l'"
echo "         tail -n 2 /tmp/G_rag_r1.log /tmp/G_rag_r3.log"
wait
echo "DONE. Total logs: $(ls $OUT/logs/ | wc -l)"
