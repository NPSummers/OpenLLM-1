import argparse
import pathlib
from dataclasses import dataclass
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)


@dataclass
class ModelHyperparams:
    context_length: int = 512
    vocab_size: Optional[int] = None


def build_tokenizer(tokenizer_path_or_name: Optional[str]) -> AutoTokenizer:
    # If local directory passed and contains tokenizer.json, load it as a fast tokenizer
    if tokenizer_path_or_name and pathlib.Path(tokenizer_path_or_name).exists():
        potential_json = pathlib.Path(tokenizer_path_or_name) / "tokenizer.json"
        if potential_json.exists():
            from transformers import PreTrainedTokenizerFast

            fast_tok = PreTrainedTokenizerFast(tokenizer_file=str(potential_json))
            # Set special tokens, must match training
            if fast_tok.unk_token is None:
                fast_tok.unk_token = "<unk>"
            if fast_tok.pad_token is None:
                fast_tok.pad_token = "<pad>"
            if fast_tok.eos_token is None:
                fast_tok.eos_token = "<eos>"
            if fast_tok.bos_token is None:
                fast_tok.bos_token = "<bos>"
            return fast_tok  # type: ignore
        # Otherwise try standard HF loading
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path_or_name, use_fast=True)
    elif tokenizer_path_or_name:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path_or_name, use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_config(tokenizer, context_length: int) -> GPT2Config:
    return GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=context_length,
        n_ctx=context_length,
        n_embd=512,
        n_layer=8,
        n_head=8,
    )


def main():
    parser = argparse.ArgumentParser(description="Train OpenGPT-1 (GPT-2-style) on your dataset.")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=str, help="Directory with cleaned .txt files")
    source.add_argument("--hf-dataset-name", type=str, help="HF dataset name, e.g. 'wikitext'")

    parser.add_argument("--hf-dataset-config", type=str, default=None, help="HF dataset config, e.g. 'wikitext-2-raw-v1'")
    parser.add_argument("--hf-split", type=str, default="train", help="Dataset split to train on")
    parser.add_argument("--text-column", type=str, default="text", help="Text column name for HF dataset")

    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--tokenizer", type=str, default=None, help="Path or HF name. If path, should contain a tokenizer.json or tokenizer files.")
    parser.add_argument("--init-from", type=str, default="scratch", help="'scratch' | 'gpt2' | local model dir")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = build_tokenizer(args.tokenizer)

    if args.data_dir:
        dataset = load_dataset("text", data_dir=args.data_dir)
        column = "text"
    else:
        dataset = load_dataset(args.hf_dataset_name, args.hf_dataset_config, split=args.hf_split)
        # Wrap into a DatasetDict-like structure for consistency
        from datasets import DatasetDict
        dataset = DatasetDict({"train": dataset})
        column = args.text_column

    def tokenize_fn(examples):
        return tokenizer(examples[column], truncation=True, max_length=args.context_length)

    # Remove all original columns so only tokenizer outputs remain
    if "train" in dataset:
        remove_columns = dataset["train"].column_names
    else:  # single Dataset
        remove_columns = dataset.column_names  # type: ignore

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=remove_columns)  # type: ignore

    # Group texts into fixed-size blocks for efficient causal LM training
    block_size = min(args.context_length, tokenizer.model_max_length if tokenizer.model_max_length and tokenizer.model_max_length > 0 else args.context_length)

    def group_texts(examples):
        # Only keep tokenizer outputs that are list-of-lists; ignore None or non-list fields
        valid_keys = [
            k for k, v in examples.items()
            if isinstance(v, list) and (len(v) == 0 or isinstance(v[0], list))
        ]
        concatenated = {k: sum(examples[k], []) for k in valid_keys}
        # Drop if nothing to group (shouldn't generally happen but keeps this robust)
        if "input_ids" not in concatenated or len(concatenated["input_ids"]) == 0:
            return {k: [] for k in ("input_ids", "attention_mask", "labels")}
        total_length = (len(concatenated["input_ids"]) // block_size) * block_size
        result = {
            k: [t[i:i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = tokenized.map(group_texts, batched=True)  # type: ignore

    # Build or load model
    init_from = args.init_from
    if init_from == "scratch":
        config = get_config(tokenizer, args.context_length)
        model = GPT2LMHeadModel(config)
    elif init_from == "gpt2":
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        # Ensure vocab size matches tokenizer
        model.resize_token_embeddings(len(tokenizer))
    else:
        # Local dir or HF repo string
        try:
            model = GPT2LMHeadModel.from_pretrained(init_from)
        except Exception:
            # Fallback to local-only
            model = GPT2LMHeadModel.from_pretrained(init_from, local_files_only=True)
        model.resize_token_embeddings(len(tokenizer))

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=max(10, args.max_steps // 20),
        max_steps=args.max_steps,
        logging_steps=50,
        save_steps=200,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_accumulation_steps=1,
        report_to=[],
        save_total_limit=2,
        weight_decay=0.1,
        lr_scheduler_type="cosine",
        seed=args.seed,
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],  # type: ignore
        data_collator=data_collator,
    )

    # Prefer the new 'processing_class' (Transformers >=4.42, future-proof for 5.x),
    # fall back to 'tokenizer' for older versions
    try:
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()


