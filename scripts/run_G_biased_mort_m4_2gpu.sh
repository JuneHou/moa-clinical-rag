#!/bin/bash
# Condition G-biased: all-Qwen, DAIH biased analyst prompts.
# MORTALITY / MIMIC-IV on 2 GPUs (0,1) — fills the mortality-mimic4 gap while the
# readmission runs occupy GPUs 2,3. QwenIntegrator sets CUDA_VISIBLE_DEVICES from
# --gpu_id internally, so we only pass --gpu_id (no shell CUDA_VISIBLE_DEVICES).
# Usage: bash DAIH/experiments/prediction/run_G_biased_mort_m4_2gpu.sh
set -e
cd <repo root>

PY=python
MANIFEST=KARE/gpt/manifests/fullset_mortality_mimic4.parquet
OUT=DAIH/results/condition_G_biased_qwen_mortality_mimic4

echo "Launching 2 shards (G-biased mortality mimic4) on GPU 0,1..."
$PY DAIH/experiments/prediction/run_condition_G_biased.py --task mortality --dataset mimic4 \
    --full_data $MANIFEST --output_dir $OUT --gpu_id 0 --shard 0 --num_shards 2 > /tmp/Gb_mort_m4_s0.log 2>&1 &
$PY DAIH/experiments/prediction/run_condition_G_biased.py --task mortality --dataset mimic4 \
    --full_data $MANIFEST --output_dir $OUT --gpu_id 1 --shard 1 --num_shards 2 > /tmp/Gb_mort_m4_s1.log 2>&1 &

echo "Monitor: watch -n 5 'ls $OUT/logs/ 2>/dev/null | wc -l'   (target ~987)"
echo "         tail -n 2 /tmp/Gb_mort_m4_s{0,1}.log"
wait
echo "ALL DONE. Total logs: $(ls $OUT/logs/ | wc -l)"
