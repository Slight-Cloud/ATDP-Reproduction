# ATDP 环境配置说明

## 环境信息

- **环境名称**: `atdp_test`
- **Python 版本**: 3.9
- **创建时间**: 2025-11-20

## 已安装核心依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| Python | 3.9.25 | 基础 Python 环境 |
| PyTorch | 2.0.1+cu117 | 深度学习框架（CUDA 11.7） |
| Transformers | 4.15.0 | HuggingFace 模型库 |
| Datasets | 1.17.0 | 数据集加载库 |
| Accelerate | 0.5.1 | 分布式训练工具 |
| numpy | 1.23.5 | 数值计算（降级以兼容 Spacy） |
| pyarrow | 6.0.1 | Apache Arrow（降级以兼容 datasets） |
| spacy | 3.2.1 | NLP 工具（含 `en_core_web_sm` 模型） |
| prv-accountant | 0.2.0 | 差分隐私预算追踪 |
| **private-transformers** | 0.1.0 | **论文原版 DP 库（可编辑模式）** |

## 环境激活

### 方式 1：使用激活脚本（推荐）

```bash
cd /home/lyk/project/ATDP
source activate_env.sh
```

### 方式 2：手动激活

```bash
conda activate atdp_test
```

## 验证环境

```bash
conda activate atdp_test
cd /home/lyk/project/ATDP

# 验证导入
python -c "
import torch
import transformers
import private_transformers
import spacy
print('✅ 所有依赖导入成功')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA 可用: {torch.cuda.is_available()}')
"
```

**预期输出**：
```
✅ 所有依赖导入成功
PyTorch: 2.0.1+cu117
CUDA 可用: True
```

## 快速测试训练

### 10 步测试（验证环境）

```bash
conda activate atdp_test
cd /home/lyk/project/ATDP

python private_run_clm_no_trainer.py \
    --model_name_or_path gpt2 \
    --train_file data/wikitext-2-raw/train.txt \
    --validation_file data/wikitext-2-raw/valid.txt \
    --output_dir ./test_env_output \
    --per_device_train_batch_size 2 \
    --max_train_steps 10 \
    --block_size 128 \
    --target_epsilon 8.0 \
    --ghost_clipping
```

**成功标志**：
- ✅ 看到 `DP Enabled with private-transformers`
- ✅ `Ghost clipping: True`
- ✅ 无 OOM 错误
- ✅ 训练正常运行 10 步

## 重要说明

### 1. numpy 版本

- **当前**: 1.23.5（从 2.0.2 降级）
- **原因**: Spacy 3.2.1 不兼容 numpy 2.x
- **影响**: 无负面影响，PyTorch 2.0.1 完全兼容

### 2. pyarrow 版本

- **当前**: 6.0.1（从 21.0.0 降级）
- **原因**: datasets 1.17.0 不兼容新版 pyarrow（缺少 `PyExtensionType`）
- **影响**: 无负面影响，数据加载正常

### 3. private-transformers 安装

```bash
# 可编辑模式安装（已完成）
pip install -e /home/lyk/project/ATDP/private-transformers/
```

**优势**：
- ✅ 代码修改立即生效
- ✅ 支持 Ghost Clipping
- ✅ 论文原版实现

### 4. Ghost Clipping 参数共享问题

- **问题**: GPT-2 的 `lm_head` 和 `embedding` 层默认共享参数
- **解决**: 代码已自动解除参数共享（clone embedding 权重到 lm_head）
- **日志**: 训练开始时会显示 `✅ Untied lm_head and embedding weights for Ghost Clipping`

### 5. 环境隔离

此环境与系统其他 Python 环境完全隔离，不会相互影响。

## 三大实验命令

### 实验 1：Redacted Fine-tuning

```bash
conda activate atdp_test
cd /home/lyk/project/ATDP

python private_run_clm_no_trainer.py \
    --model_name_or_path gpt2 \
    --train_file data/dedup_wiki_entity_person_mask_consec-3.3/train.txt \
    --validation_file data/dedup_wiki_entity_person_mask_consec-3.3/valid.txt \
    --output_dir ./output_redacted \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --num_train_epochs 3 \
    --learning_rate 5e-4 \
    --block_size 128 \
    --disable_dp
```

### 实验 2：ATDP Post-processing ⭐

```bash
conda activate atdp_test
cd /home/lyk/project/ATDP

python private_run_clm_no_trainer.py \
    --model_name_or_path ./output_redacted \
    --train_file data/wikitext-2-raw/train.txt \
    --validation_file data/wikitext-2-raw/valid.txt \
    --output_dir ./output_atdp \
    --token_freq_file data/wikitext-2/max_cnts_12000.csv \
    --sensitive_threshold 100.0 \
    --non_sensitive_weight 0.2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --num_train_epochs 2 \
    --learning_rate 1e-4 \
    --block_size 128 \
    --target_epsilon 3.0 \
    --max_grad_norm 1.0 \
    --ghost_clipping
```

### 实验 3：DP-SGD Baseline

```bash
conda activate atdp_test
cd /home/lyk/project/ATDP

python private_run_clm_no_trainer.py \
    --model_name_or_path gpt2 \
    --train_file data/wikitext-2-raw/train.txt \
    --validation_file data/wikitext-2-raw/valid.txt \
    --output_dir ./output_baseline_dp \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --num_train_epochs 3 \
    --learning_rate 5e-4 \
    --block_size 128 \
    --target_epsilon 3.0 \
    --max_grad_norm 1.0 \
    --ghost_clipping
```

## 监控与调试

### 查看显存占用

```bash
watch -n 1 nvidia-smi
```

### 后台运行训练

```bash
nohup python private_run_clm_no_trainer.py [...参数...] > train.log 2>&1 &

# 实时查看日志
tail -f train.log
```

### 查找训练进程

```bash
ps aux | grep private_run_clm
```

## 环境管理

### 删除环境

```bash
conda deactivate
conda env remove -n atdp_test
```

### 重建环境

```bash
cd /home/lyk/project/ATDP
conda create -n atdp_test python=3.9 -y
conda activate atdp_test
pip install -r final_requirements.txt
pip install numpy==1.23.5 pyarrow==6.0.1  # 降级兼容版本
pip install prv-accountant spacy==3.2.1
python -m spacy download en_core_web_sm
pip install -e private-transformers/
```

## 故障排查

### 问题 1: 导入 spacy 报错 numpy.dtype size changed

**解决**：
```bash
conda activate atdp_test
pip install numpy==1.23.5
```

### 问题 2: 找不到 private_transformers

**解决**：
```bash
conda activate atdp_test
cd /home/lyk/project/ATDP
pip install -e private-transformers/
```

### 问题 3: pyarrow 导致 datasets 报错

**错误信息**:
```
AttributeError: module 'pyarrow' has no attribute 'PyExtensionType'
```

**解决**：
```bash
conda activate atdp_test
pip install pyarrow==6.0.1
```

### 问题 4: Ghost Clipping 参数共享错误

**错误信息**:
```
ValueError: Ghost clipping does not support parameter sharing. 
Parameter sharing may be due to default parameter sharing between lm_head and embedding.
```

**解决**：代码已自动处理，无需手动操作。训练时会显示：
```
✅ Untied lm_head and embedding weights for Ghost Clipping
```

### 问题 5: CUDA out of memory

**解决**：
- 降低 `--per_device_train_batch_size` 到 1
- 增加 `--gradient_accumulation_steps`
- 确保开启 `--ghost_clipping`
- 降低 `--block_size` 到 64

## 联系与支持

- 论文仓库: https://github.com/1784035059/ATDP
- 环境配置完成时间: 2025-11-20
- Python: 3.9.25
- CUDA: 11.7
