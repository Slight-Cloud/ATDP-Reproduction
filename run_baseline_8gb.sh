#!/bin/bash
# 不使用ATDP权重的基准DP-SGD训练（8GB显存优化）

echo "========================================"
echo "8GB显存优化 - 基准DP-SGD训练（无ATDP）"
echo "========================================"

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export CUDA_LAUNCH_BLOCKING=0

python private_run_clm_no_trainer_lowmem.py \
    --model_name_or_path gpt2 \
    --train_file data/wikitext-2-raw/train.txt \
    --validation_file data/wikitext-2-raw/valid.txt \
    --output_dir ./output_baseline_dp_8gb \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 64 \
    --max_train_steps 200 \
    --learning_rate 5e-4 \
    --block_size 64 \
    --log_file training_baseline_8gb.log

echo "========================================"
echo "基准训练完成！"
echo "========================================"
