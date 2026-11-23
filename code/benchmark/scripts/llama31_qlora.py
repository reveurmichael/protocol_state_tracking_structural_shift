"""Train a Llama 3.1-compatible 4-bit QLoRA adapter on compact-delta JSONL."""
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
    set_seed,
)


def chat_text(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """Use Qwen's thinking flag when available, but stay compatible with Llama templates."""
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


class JsonlSFTDataset(Dataset[dict[str, list[int]]]):
    def __init__(self, path: Path, tokenizer: Any, max_samples: int | None, max_length: int) -> None:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if max_samples is not None:
            rows = rows[:max_samples]
        self.items: list[dict[str, list[int]]] = []
        for row in rows:
            messages = row["messages"]
            prompt_ids = tokenizer(
                chat_text(tokenizer, messages[:-1], True), add_special_tokens=False
            )["input_ids"]
            answer_ids = tokenizer(
                messages[-1]["content"] + (tokenizer.eos_token or ""), add_special_tokens=False
            )["input_ids"]
            ids = (prompt_ids + answer_ids)[:max_length]
            prompt_len = min(len(prompt_ids), len(ids))
            self.items.append({
                "input_ids": ids,
                "labels": ([-100] * prompt_len + ids[prompt_len:])[: len(ids)],
            })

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--dev-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-dev-samples", type=int, default=None)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this command on the 4090 server.")
    set_seed(args.seed)
    model_path, output_dir = Path(args.model_path), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), quantization_config=quant, device_map="auto",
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
    train = JsonlSFTDataset(Path(args.data_path), tokenizer, args.max_train_samples, args.max_length)
    dev = JsonlSFTDataset(Path(args.dev_path), tokenizer, args.max_dev_samples, args.max_length)
    if not train or not dev:
        raise RuntimeError("Training and development datasets must not be empty.")
    training_args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, logging_steps=1, save_strategy="epoch",
        eval_strategy="epoch", bf16=True, optim="paged_adamw_8bit",
        gradient_checkpointing=True, report_to="none", remove_unused_columns=False,
        lr_scheduler_type="cosine", save_total_limit=1, seed=args.seed,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=dev,
        data_collator=DataCollator(tokenizer.pad_token_id),
    )
    print(json.dumps({"seed": args.seed, "train": len(train), "dev": len(dev),
                      "model_path": str(model_path), "max_length": args.max_length}, ensure_ascii=False))
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "train_config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"QLoRA adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
