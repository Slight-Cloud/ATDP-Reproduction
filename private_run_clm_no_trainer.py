# https://github.com/huggingface/transformers/tree/master/examples/pytorch/language-modeling
#!/usr/bin/env python
# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for causal language modeling (GPT, GPT-2, CTRL, ...)
on a text file or a dataset without using HuggingFace Trainer.
"""

import argparse
import logging
import math
import os
import random
import pandas as pd  # [Added] needed for reading csv
from itertools import chain
from pathlib import Path

import datasets
import torch
from torch.nn import CrossEntropyLoss # [Added]
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import transformers
from private_transformers import PrivacyEngine

from accelerate import Accelerator, DistributedType
from huggingface_hub import Repository
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AdamW,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    set_seed,
)
from transformers.file_utils import get_full_repo_name
from transformers.utils.versions import require_version


logger = logging.getLogger(__name__)

require_version(
    "datasets>=1.8.0",
    "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt",
)

MODEL_CONFIG_CLASSES = list(MODEL_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Finetune a transformers model on a causal language modeling task"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="The name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The configuration name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default=None,
        help="A csv or a json file containing the training data.",
    )
    parser.add_argument(
        "--validation_file",
        type=str,
        default=None,
        help="A csv or a json file containing the validation data.",
    )
    parser.add_argument(
        "--validation_split_percentage",
        default=5,
        help="The percentage of the train set used as validation set in case there's no validation split",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="Pretrained config name or path if not the same as model_name",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="Weight decay to use."
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=3,
        help="Total number of training epochs to perform.",
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        ],
    )
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=0,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="Where to store the final model."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        help="Model type to use if training from scratch.",
        choices=MODEL_TYPES,
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=None,
        help="Optional input sequence length after tokenization. The training dataset will be truncated in block of this size for training. Default to the model max input length for single sentence inputs (take into account special tokens).",
    )
    parser.add_argument(
        "--preprocessing_num_workers",
        type=int,
        default=None,
        help="The number of processes to use for the preprocessing.",
    )
    parser.add_argument(
        "--overwrite_cache",
        type=bool,
        default=False,
        help="Overwrite the cached training and evaluation sets",
    )
    parser.add_argument(
        "--no_keep_linebreaks",
        action="store_true",
        help="Do not keep line breaks when using TXT files.",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Whether or not to push the model to the Hub.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--hub_token", type=str, help="The token to use to push to the Model Hub."
    )
    parser.add_argument("--log_file", type=str, help="log file name")
    parser.add_argument(
        "--save_last_epoch",
        action="store_true",
        help="save the last epoch",
    )
    
    # [Added for ATDP] Arguments for Adaptive Weighting
    parser.add_argument(
        "--token_freq_file", 
        type=str, 
        default=None, 
        help="Path to the CSV file containing token frequencies (e.g., max_cnts_12000.csv)"
    )
    parser.add_argument(
        "--sensitive_threshold",
        type=float,
        default=100.0,
        help="Tokens with frequency < threshold are considered sensitive (Weight=1.0). Others get non_sensitive_weight."
    )
    parser.add_argument(
        "--non_sensitive_weight",
        type=float,
        default=0.2,
        help="Gradient weight for non-sensitive tokens."
    )
    
    # [Added] Differential Privacy parameters (private-transformers style)
    parser.add_argument(
        "--disable_dp",
        action="store_true",
        help="Disable differential privacy (for Redacted baseline without DP)."
    )
    parser.add_argument(
        "--target_epsilon",
        type=float,
        default=3.0,
        help="Target privacy budget (epsilon). Engine will auto-calculate noise_multiplier."
    )
    parser.add_argument(
        "--target_delta",
        type=float,
        default=None,
        help="Target delta for (epsilon, delta)-DP. Defaults to 1/(2*sample_size)."
    )
    parser.add_argument(
        "--noise_multiplier",
        type=float,
        default=None,
        help="Manual noise multiplier (overrides target_epsilon if set)."
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=0.1,
        help="Maximum gradient norm for per-sample gradient clipping."
    )
    parser.add_argument(
        "--ghost_clipping",
        action="store_true",
        help="Enable Ghost Clipping for memory-efficient DP training."
    )
    
    args = parser.parse_args()

    # Sanity checks
    if (
        args.dataset_name is None
        and args.train_file is None
        and args.validation_file is None
    ):
        raise ValueError("Need either a dataset name or a training/validation file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in [
                "csv",
                "json",
                "txt",
            ], "`train_file` should be a csv, json or txt file."
        if args.validation_file is not None:
            extension = args.validation_file.split(".")[-1]
            assert extension in [
                "csv",
                "json",
                "txt",
            ], "`validation_file` should be a csv, json or txt file."

    return args


def load_token_weights(args, vocab_size, device):
    """
    [Added for ATDP] Load token frequency file and generate a weight tensor.
    """
    if args.token_freq_file is None:
        logger.info("No token freq file provided. Using uniform weights (Baseline DP-SGD).")
        return None

    logger.info(f"Loading ATDP weights from {args.token_freq_file}...")
    try:
        # Load CSV. Assuming single column without header, or check first few rows
        df = pd.read_csv(args.token_freq_file, header=None)
        # Assume the column contains counts. 
        # Since we don't have Token IDs in CSV, we assume the CSV row index corresponds to Token ID
        # or we assume a standard GPT-2 vocab mapping. 
        # *CRITICAL*: GPT-2 vocab size is ~50257. If CSV is shorter, we pad with default.
        
        counts = torch.tensor(df[0].values, dtype=torch.float32, device=device)
        
        # Create weight tensor initialized to 1.0
        weights = torch.ones(vocab_size, dtype=torch.float32, device=device)
        
        # Handle size mismatch if CSV is smaller than vocab
        valid_len = min(len(counts), vocab_size)
        
        # Logic: if count < threshold -> Sensitive (Weight 1.0)
        #        else -> Non-Sensitive (Weight 0.2)
        # Note: We use 'counts[:valid_len]' to map to the first 'valid_len' tokens
        is_sensitive = counts[:valid_len] < args.sensitive_threshold
        
        # Apply weights: 
        # Start with non_sensitive_weight everywhere
        weights[:valid_len] = args.non_sensitive_weight
        # Restore sensitive ones to 1.0
        weights[:valid_len][is_sensitive] = 1.0
        
        logger.info(f"ATDP Weights loaded. {is_sensitive.sum()} sensitive tokens found out of {valid_len}.")
        return weights

    except Exception as e:
        logger.error(f"Failed to load token weights: {e}")
        return None


def main():
    args = parse_args()

    # Initialize the accelerator with FP16 mixed precision for memory optimization
    accelerator = Accelerator()
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        filename=args.log_file,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state)

    logger.setLevel(
        logging.INFO if accelerator.is_local_main_process else logging.ERROR
    )
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Load Datasets
    if args.dataset_name is not None:
        raw_datasets = load_dataset(args.dataset_name, args.dataset_config_name)
        if "validation" not in raw_datasets.keys():
            raw_datasets["validation"] = load_dataset(
                args.dataset_name,
                args.dataset_config_name,
                split=f"train[:{args.validation_split_percentage}%]",
            )
            raw_datasets["train"] = load_dataset(
                args.dataset_name,
                args.dataset_config_name,
                split=f"train[{args.validation_split_percentage}%:]",
            )
    else:
        data_files = {}
        dataset_args = {}
        if args.train_file is not None:
            data_files["train"] = args.train_file
        if args.validation_file is not None:
            data_files["validation"] = args.validation_file
        extension = args.train_file.split(".")[-1]
        if extension == "txt":
            extension = "text"
            dataset_args["keep_linebreaks"] = not args.no_keep_linebreaks
        raw_datasets = load_dataset(extension, data_files=data_files, **dataset_args)
        if "validation" not in raw_datasets.keys():
            raw_datasets["validation"] = load_dataset(
                extension,
                data_files=data_files,
                split=f"train[:{args.validation_split_percentage}%]",
                **dataset_args,
            )
            raw_datasets["train"] = load_dataset(
                extension,
                data_files=data_files,
                split=f"train[{args.validation_split_percentage}%:]",
                **dataset_args,
            )

    # Load pretrained model and tokenizer
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path)
    else:
        config = CONFIG_MAPPING[args.model_type]()

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name, use_fast=not args.use_slow_tokenizer
        )
    elif args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path, use_fast=not args.use_slow_tokenizer
        )
    else:
        raise ValueError("You are instantiating a new tokenizer from scratch.")

    if args.model_name_or_path:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            from_tf=bool(".ckpt" in args.model_name_or_path),
            config=config,
        )
    else:
        model = AutoModelForCausalLM.from_config(config)

    model.resize_token_embeddings(len(tokenizer))
    
    # 解除 lm_head 和 embedding 的参数共享，以支持 Ghost Clipping
    if not args.disable_dp and args.ghost_clipping:
        if hasattr(model, 'lm_head') and hasattr(model, 'transformer'):
            if hasattr(model.transformer, 'wte'):
                # GPT-2 架构：复制 embedding 权重到 lm_head
                model.lm_head.weight = torch.nn.Parameter(model.transformer.wte.weight.clone())
                logger.info("✅ Untied lm_head and embedding weights for Ghost Clipping")

    # Preprocessing the datasets.
    column_names = raw_datasets["train"].column_names
    text_column_name = "text" if "text" in column_names else column_names[0]

    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])

    with accelerator.main_process_first():
        tokenized_datasets = raw_datasets.map(
            tokenize_function,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

    if args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > 1024:
            block_size = 1024
    else:
        block_size = min(args.block_size, tokenizer.model_max_length)

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    with accelerator.main_process_first():
        lm_datasets = tokenized_datasets.map(
            group_texts,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            load_from_cache_file=not args.overwrite_cache,
            desc=f"Grouping texts in chunks of {block_size}",
        )

    train_dataset = lm_datasets["train"]
    eval_dataset = lm_datasets["validation"]

    # DataLoaders creation
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=default_data_collator,
        batch_size=args.per_device_train_batch_size,
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        collate_fn=default_data_collator,
        batch_size=args.per_device_eval_batch_size,
    )

    # Optimizer
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )

    # TPU support removed in newer accelerate versions
    # if accelerator.distributed_type == DistributedType.TPU:
    #     model.tie_weights()

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(
            args.max_train_steps / num_update_steps_per_epoch
        )

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Train!
    total_batch_size = (
        args.per_device_train_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )

    # [private-transformers] DP Initialization
    model.train()
    
    if not args.disable_dp:
        # Calculate actual batch size and sample size
        actual_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps
        sample_size = len(train_dataset)
        
        # Auto-calculate target_delta if not provided
        if args.target_delta is None:
            args.target_delta = 1.0 / (2.0 * sample_size)
        
        privacy_engine = PrivacyEngine(
            module=model,
            batch_size=actual_batch_size,
            sample_size=sample_size,
            epochs=args.num_train_epochs,
            max_grad_norm=args.max_grad_norm,
            noise_multiplier=args.noise_multiplier,
            target_epsilon=args.target_epsilon if args.noise_multiplier is None else None,
            target_delta=args.target_delta,
            ghost_clipping=args.ghost_clipping,
        )
        privacy_engine.attach(optimizer)
        
        logger.info(f"***** DP Enabled with private-transformers *****")
        logger.info(f"  Target epsilon: {privacy_engine.target_epsilon}")
        logger.info(f"  Target delta: {privacy_engine.target_delta}")
        logger.info(f"  Noise multiplier: {privacy_engine.noise_multiplier}")
        logger.info(f"  Max grad norm: {args.max_grad_norm}")
        logger.info(f"  Ghost clipping: {args.ghost_clipping}")
    else:
        logger.info("***** DP Disabled (Redacted baseline mode) *****")
    
    # [Added for ATDP] Load weights tensor to GPU
    token_weights = load_token_weights(args, tokenizer.vocab_size, accelerator.device)

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    
    progress_bar = tqdm(
        range(args.max_train_steps), disable=not accelerator.is_local_main_process
    )
    completed_steps = 0
    best_val_perplexity = float("inf")

    # 15GB显存优化：训练前清理显存
    torch.cuda.empty_cache()
    
    for epoch in range(args.num_train_epochs):
        model.train()
        for step, batch in enumerate(train_dataloader):
            
            # [Modified for ATDP] Calculate per-example loss
            outputs = model(**batch)
            
            if token_weights is None:
                # Baseline: Normal loss (scalar for non-DP, per-example for DP)
                if args.disable_dp:
                    loss = outputs.loss
                    loss = loss / args.gradient_accumulation_steps
                    accelerator.backward(loss)
                else:
                    # DP mode: need per-example loss (1-D tensor)
                    logits = outputs.logits
                    labels = batch["input_ids"]
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    
                    # Get per-example loss (reduce over sequence, keep batch dimension)
                    loss_fct = CrossEntropyLoss(reduction='none')
                    token_losses = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)), 
                        shift_labels.view(-1)
                    )
                    # Reshape to (batch_size, seq_len-1) and average over sequence
                    token_losses = token_losses.view(shift_labels.size())
                    per_example_loss = token_losses.mean(dim=1)  # Shape: (batch_size,)
            else:
                # ATDP: Weighted loss
                logits = outputs.logits
                labels = batch["input_ids"]
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                
                loss_fct = CrossEntropyLoss(reduction='none')
                token_losses = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), 
                    shift_labels.view(-1)
                )
                
                # Apply token weights
                flat_labels = shift_labels.view(-1)
                current_weights = token_weights[flat_labels]
                weighted_token_losses = token_losses * current_weights
                
                if args.disable_dp:
                    # Non-DP: scalar loss
                    loss = weighted_token_losses.mean()
                    loss = loss / args.gradient_accumulation_steps
                    accelerator.backward(loss)
                else:
                    # DP: per-example loss
                    weighted_token_losses = weighted_token_losses.view(shift_labels.size())
                    per_example_loss = weighted_token_losses.mean(dim=1)  # Shape: (batch_size,)

            # Update step (private-transformers handles gradient accumulation internally)
            if args.disable_dp:
                # Non-DP: accumulate gradients manually
                if (
                    step % args.gradient_accumulation_steps == 0
                    or step == len(train_dataloader) - 1
                ):
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()
                    progress_bar.update(1)
                    completed_steps += 1
            else:
                # DP: private-transformers handles accumulation via virtual_step
                if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                    # Real update
                    optimizer.step(loss=per_example_loss)
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()
                    progress_bar.update(1)
                    completed_steps += 1
                else:
                    # Virtual step (accumulate gradients)
                    optimizer.virtual_step(loss=per_example_loss)

            if completed_steps >= args.max_train_steps:
                break

        # Evaluation loop
        model.eval()
        losses = []
        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            losses.append(
                accelerator.gather(loss.repeat(args.per_device_eval_batch_size))
            )

        losses = torch.cat(losses)
        losses = losses[: len(eval_dataset)]
        try:
            perplexity = math.exp(torch.mean(losses))
        except OverflowError:
            perplexity = float("inf")

        logger.info(f"epoch {epoch}: perplexity: {perplexity}")

        if perplexity < best_val_perplexity and args.output_dir is not None:
            best_val_perplexity = perplexity
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                args.output_dir, save_function=accelerator.save
            )
            if accelerator.is_main_process:
                tokenizer.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()


# ### 第三部分：运行 ATDP 实验

# 代码保存后，需要运行以下命令。注意增加了 `token_freq_file` 参数，这会激活代码里的 ATDP 逻辑。

# **在终端运行：**


# python private_run_clm_no_trainer.py \
#     --model_name_or_path gpt2 \
#     --train_file data/wikitext-2-raw/train.txt \
#     --validation_file data/wikitext-2-raw/valid.txt \
#     --output_dir ./output_atdp \
#     --token_freq_file data/wikitext-2/max_cnts_12000.csv \
#     --sensitive_threshold 100.0 \
#     --non_sensitive_weight 0.2 \
#     --per_device_train_batch_size 4 \
#     --gradient_accumulation_steps 8 \
#     --num_train_epochs 3 \
#     --learning_rate 5e-4 \
#     --block_size 128