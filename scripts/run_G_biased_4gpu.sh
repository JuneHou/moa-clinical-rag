#!/bin/bash
# Condition G-biased: all-Qwen, DAIH biased analyst prompts, 4-GPU parallel.
# 3 Qwen calls per sample (~30s each) → ~2h for 996 samples across 4 GPUs.
# Usage: bash DAIH/experiments/prediction/run_G_biased_4gpu.sh
set -e
cd <repo root>

PY=python
MANIFEST=KARE/gpt/manifests/fullset_mortality_mimic3.parquet
OUT=DAIH/results/condition_G_biased_qwen_mortality_mimic3

echo "Launching 4 shards (G-biased)..."
CUDA_VISIBLE_DEVICES=0 $PY DAIH/experiments/prediction/run_condition_G_biased.py --full_data $MANIFEST --output_dir $OUT --gpu_id 0 --shard 0 --num_shards 4 > /tmp/G_biased_s0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY DAIH/experiments/prediction/run_condition_G_biased.py --full_data $MANIFEST --output_dir $OUT --gpu_id 1 --shard 1 --num_shards 4 > /tmp/G_biased_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY DAIH/experiments/prediction/run_condition_G_biased.py --full_data $MANIFEST --output_dir $OUT --gpu_id 2 --shard 2 --num_shards 4 > /tmp/G_biased_s2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY DAIH/experiments/prediction/run_condition_G_biased.py --full_data $MANIFEST --output_dir $OUT --gpu_id 3 --shard 3 --num_shards 4 > /tmp/G_biased_s3.log 2>&1 &

echo "Monitor: watch -n 5 'ls $OUT/logs/ 2>/dev/null | wc -l'"
echo "         tail -n 2 /tmp/G_biased_s{0,1,2,3}.log"
wait
echo "ALL DONE. Total logs: $(ls $OUT/logs/ | wc -l)"
