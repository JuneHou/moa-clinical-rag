#!/bin/bash
# Run Condition G (CoT, all-Qwen) on full mimic3 set across 4 GPUs in parallel.
# Each GPU processes 1/4 of the 996 samples. All write to the same output dir.
# Usage: bash DAIH/experiments/prediction/run_G_cot_4gpu.sh
set -e
cd <repo root>

PY=python
MANIFEST=KARE/gpt/manifests/fullset_mortality_mimic3.parquet
COT_LOGS=KARE/results/multi_agent_binary/cot_mor_Qwen_Qwen2.5_7B_Instruct/debate_logs
OUT=DAIH/results/condition_G_cot_fullset_mimic3

echo "Launching 4 shards..."
CUDA_VISIBLE_DEVICES=0 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $COT_LOGS --output_dir $OUT --gpu_id 0 --shard 0 --num_shards 4 > /tmp/G_cot_s0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $COT_LOGS --output_dir $OUT --gpu_id 1 --shard 1 --num_shards 4 > /tmp/G_cot_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $COT_LOGS --output_dir $OUT --gpu_id 2 --shard 2 --num_shards 4 > /tmp/G_cot_s2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY DAIH/experiments/prediction/run_condition_G.py --full_data $MANIFEST --qwen_log_dir $COT_LOGS --output_dir $OUT --gpu_id 3 --shard 3 --num_shards 4 > /tmp/G_cot_s3.log 2>&1 &

echo "All 4 shards running. Monitor with:"
echo "  watch -n 5 'ls $OUT/logs/ 2>/dev/null | wc -l'"
echo "  tail -n 3 /tmp/G_cot_s{0,1,2,3}.log"
wait
echo "ALL DONE. Total logs: $(ls $OUT/logs/ | wc -l)"
