#!/bin/bash
# Run Condition H'+RAG (single-agent + retrieval) on full mimic3 across 2 shards.
#
# MedCorp2 init hard-codes cuda:1 for its MedCorp FAISS index and cuda:0 for UMLS.
# Each shard therefore needs 2 visible GPUs: vLLM + UMLS share cuda:0, MedCorp uses cuda:1.
# Two shards × 2 GPUs each = all 4 GPUs utilised.
#
# Usage: bash DAIH/experiments/prediction/run_H_rag_4gpu.sh
set -e
cd <repo root>

PY=python
MANIFEST=KARE/gpt/manifests/fullset_mortality_mimic3.parquet
OUT=DAIH/results/condition_H_rag_qwen_mortality_mimic3

echo "Launching 2 shards (2 GPUs each)..."
# Shard 0: GPUs 0,1 — vLLM on cuda:0, MedCorp FAISS on cuda:1
CUDA_VISIBLE_DEVICES=0,1 $PY DAIH/experiments/prediction/run_condition_H_rag.py \
    --full_data $MANIFEST --output_dir $OUT --gpu_id 0 --shard 0 --num_shards 2 \
    > /tmp/H_rag_s0.log 2>&1 &

# Shard 1: GPUs 2,3 — vLLM on cuda:0, MedCorp FAISS on cuda:1
CUDA_VISIBLE_DEVICES=2,3 $PY DAIH/experiments/prediction/run_condition_H_rag.py \
    --full_data $MANIFEST --output_dir $OUT --gpu_id 0 --shard 1 --num_shards 2 \
    > /tmp/H_rag_s1.log 2>&1 &

echo "Monitor: watch -n 5 'ls $OUT/logs/ 2>/dev/null | wc -l'"
echo "         tail -n 3 /tmp/H_rag_s0.log /tmp/H_rag_s1.log"
wait
echo "ALL DONE. Total logs: $(ls $OUT/logs/ | wc -l)"
