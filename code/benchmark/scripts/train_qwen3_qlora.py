from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


class JsonlSFTDataset(Dataset[dict[str, list[int]]]):
    def __init__(self, path: Path, tokenizer: Any, max_samples: int | None, max_length: int) -> None:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if max_samples is not None:
            rows = rows[:max_samples]
        self.items: list[dict[str, list[int]]] = []
        for row in rows:
            messages = row["messages"]
            prompt_messages = messages[:-1]
            answer = messages[-1]["content"]
            prompt = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
            ids = (prompt_ids + answer_ids)[:max_length]
            prompt_len = min(len(prompt_ids), len(ids))
            labels = [-100] * prompt_len + ids[prompt_len:]
            labels = labels[: len(ids)]
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.items[index]


class DataCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        length = max(len(x["input_ids"]) for x in features)
        ids, labels, masks = [], [], []
        for item in features:
            padding = length - len(item["input_ids"])
            ids.append(item["input_ids"] + [self.pad_token_id] * padding)
            labels.append(item["labels"] + [-100] * padding)
            masks.append([1] * len(item["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-8B 4-bit NF4 QLoRA SFT")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--dev-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-dev-samples", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check nvidia-smi and torch.cuda.is_available().")
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), quantization_config=quantization, device_map="auto",
        torch_dtype=torch.bfloat16, local_files_only=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    model.print_trainable_parameters()

    train_dataset = JsonlSFTDataset(Path(args.data_path), tokenizer, args.max_train_samples, args.max_length)
    dev_dataset = JsonlSFTDataset(Path(args.dev_path), tokenizer, args.max_dev_samples, args.max_length)
    if not train_dataset or not dev_dataset:
        raise RuntimeError("Training and development datasets must not be empty.")
    training_args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, logging_steps=1, save_strategy="epoch",
        eval_strategy="epoch", bf16=True, optim="paged_adamw_8bit",
        gradient_checkpointing=True, report_to="none", remove_unused_columns=False,
        warmup_ratio=0.05, lr_scheduler_type="cosine", save_total_limit=1,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=dev_dataset,
        data_collator=DataCollator(tokenizer.pad_token_id),
    )
    print(f"train samples: {len(train_dataset)}, dev samples: {len(dev_dataset)}")
    print("Qwen3 thinking mode: disabled")
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"QLoRA adapter saved to: {output_dir}")


if __name__ == "__main__":
    main()
