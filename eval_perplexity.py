#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评估语言模型的 Perplexity (PPL)
用法:
    python eval_perplexity.py --model_path ./output_redacted_8gb --test_file data/wikitext-2-raw/test.txt
"""

import argparse
import logging
import math
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    default_data_collator,
)

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="模型路径（如 ./output_redacted_8gb 或 gpt2）",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="data/wikitext-2-raw/test.txt",
        help="测试数据文件",
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=128,
        help="序列长度（与训练时保持一致）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="评估批次大小",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="设备（cuda 或 cpu）",
    )
    args = parser.parse_args()

    # 加载模型和 tokenizer
    logger.info(f"从 {args.model_path} 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model.to(args.device)
    model.eval()

    # 加载测试数据
    logger.info(f"加载测试数据: {args.test_file}")
    data_files = {"test": args.test_file}
    extension = args.test_file.split(".")[-1]
    if extension == "txt":
        extension = "text"
    
    raw_datasets = load_dataset(extension, data_files=data_files, keep_linebreaks=True)
    
    # Tokenize
    def tokenize_function(examples):
        return tokenizer(examples["text"])
    
    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=raw_datasets["test"].column_names,
        desc="Tokenizing test data",
    )
    
    # 分组为固定长度
    def group_texts(examples):
        from itertools import chain
        
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        
        if total_length >= args.block_size:
            total_length = (total_length // args.block_size) * args.block_size
        
        result = {
            k: [t[i : i + args.block_size] for i in range(0, total_length, args.block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result
    
    lm_datasets = tokenized_datasets.map(
        group_texts,
        batched=True,
        desc=f"Grouping texts in chunks of {args.block_size}",
    )
    
    test_dataset = lm_datasets["test"]
    
    # 创建 DataLoader
    test_dataloader = DataLoader(
        test_dataset,
        collate_fn=default_data_collator,
        batch_size=args.batch_size,
    )
    
    # 计算 Perplexity
    logger.info("开始计算 Perplexity...")
    losses = []
    
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Evaluating"):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            losses.append(loss.item())
    
    # 计算平均 loss 和 perplexity
    avg_loss = sum(losses) / len(losses)
    perplexity = math.exp(avg_loss)
    
    # 输出结果
    print("\n" + "="*60)
    print(f"📊 评估结果")
    print("="*60)
    print(f"模型路径: {args.model_path}")
    print(f"测试文件: {args.test_file}")
    print(f"测试样本数: {len(test_dataset)}")
    print(f"序列长度: {args.block_size}")
    print(f"-"*60)
    print(f"平均 Loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
    print("="*60)
    
    # 保存结果到文件
    result_file = f"{args.model_path.replace('/', '_')}_perplexity.txt"
    with open(result_file, "w") as f:
        f.write(f"Model: {args.model_path}\n")
        f.write(f"Test file: {args.test_file}\n")
        f.write(f"Test samples: {len(test_dataset)}\n")
        f.write(f"Block size: {args.block_size}\n")
        f.write(f"Average Loss: {avg_loss:.4f}\n")
        f.write(f"Perplexity: {perplexity:.4f}\n")
    
    logger.info(f"✅ 结果已保存到: {result_file}")


if __name__ == "__main__":
    main()
