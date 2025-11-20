#!/bin/bash
# 8GB显存优化运行脚本
# 针对使用Opacus的差分隐私训练进行内存优化

echo "========================================"
echo "8GB显存优化的ATDP训练脚本"
echo "========================================"

# 设置CUDA环境变量以优化显存使用
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export CUDA_LAUNCH_BLOCKING=0

# 显存优化的关键参数说明：
# - per_device_train_batch_size=1  : Opacus要求的物理batch必须为1
# - gradient_accumulation_steps=64 : 通过梯度累积增大有效batch size
# - block_size=64                  : 减小序列长度以降低显存占用
# - max_train_steps=200            : 快速测试，可根据需要调整
# - use_gradient_checkpointing     : 启用梯度检查点（可选，会降低速度但节省显存）

python private_run_clm_no_trainer_lowmem.py \
    --model_name_or_path gpt2 \
    --train_file data/wikitext-2-raw/train.txt \
    --validation_file data/wikitext-2-raw/valid.txt \
    --output_dir ./output_atdp_8gb \
    --token_freq_file data/wikitext-2/max_cnts_12000.csv \
    --sensitive_threshold 100.0 \
    --non_sensitive_weight 0.2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 64 \
    --max_train_steps 200 \
    --learning_rate 5e-4 \
    --block_size 64 \
    --log_file training_8gb.log

# 如果上面的配置仍然OOM，尝试以下超低内存配置：
# python private_run_clm_no_trainer_lowmem.py \
#     --model_name_or_path gpt2 \
#     --train_file data/wikitext-2-raw/train.txt \
#     --validation_file data/wikitext-2-raw/valid.txt \
#     --output_dir ./output_atdp_8gb_ultra \
#     --token_freq_file data/wikitext-2/max_cnts_12000.csv \
#     --sensitive_threshold 100.0 \
#     --non_sensitive_weight 0.2 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 128 \
#     --max_train_steps 100 \
#     --learning_rate 5e-4 \
#     --block_size 32 \
#     --use_gradient_checkpointing \
#     --log_file training_8gb_ultra.log

echo "========================================"
echo "训练完成！检查 output_atdp_8gb/ 目录"
echo "========================================"
