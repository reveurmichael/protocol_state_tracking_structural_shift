from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from protocol_state_tracking.evaluation import score_predictions
from protocol_state_tracking.formatting import parse_prediction
from protocol_state_tracking.rendering import Supervision

SYSTEM_PROMPT = "Follow the task exactly. Return only one strict JSON object without markdown."


class SupervisionDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": row["input"]}],
                tokenize=False, add_generation_prompt=True,
            )
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(row["target"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
            input_ids = (prompt_ids + target_ids)[:max_length]
            prompt_length = min(len(prompt_ids), max_length)
            labels = [-100] * prompt_length + input_ids[prompt_length:]
            self.samples.append({"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels)})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.samples[index]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collate(samples: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    length = max(len(sample["input_ids"]) for sample in samples)
    ids, labels, masks = [], [], []
    for sample in samples:
        padding = length - len(sample["input_ids"])
        ids.append(torch.cat((sample["input_ids"], torch.full((padding,), pad_token_id))))
        labels.append(torch.cat((sample["labels"], torch.full((padding,), -100))))
        masks.append(torch.cat((torch.ones(len(sample["input_ids"])), torch.zeros(padding))))
    return {"input_ids": torch.stack(ids).long(), "labels": torch.stack(labels).long(),
            "attention_mask": torch.stack(masks).long()}


def paired_batches(row_count: int, seed: int) -> list[list[int]]:
    if row_count % 2:
        raise ValueError("paired training data must contain an even number of rows")
    pairs = [[index, index + 1] for index in range(0, row_count, 2)]
    random.Random(seed).shuffle(pairs)
    return pairs


def predict_rows(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], supervision: Supervision,
    max_length: int, max_new_tokens: int,
) -> list[dict[str, Any]]:
    model.eval()
    predictions: list[dict[str, Any]] = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["input"]}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to("cuda")
        with torch.inference_mode():
            output: Any = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                         pad_token_id=tokenizer.eos_token_id)
        decoded = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        raw = cast(str, decoded).strip()
        try:
            prediction = parse_prediction(raw, supervision)
            parse_success = True
        except ValueError:
            prediction, parse_success = {}, False
        predictions.append({"trace_id": row["trace_id"], "supervision": supervision,
                            "label": json.loads(row["target"]), "raw_prediction": raw,
                            "prediction": prediction, "parse_success": parse_success})
    return predictions


def train_and_evaluate(root: Path, supervision: Supervision, config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    model_factory = cast(Any, AutoModelForCausalLM)
    model: Any = model_factory.from_pretrained(config["model_name"], dtype=torch.float16).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    model.print_trainable_parameters()
    data_root = root / config.get("data_root", "data/supervision")
    output_root = root / "outputs" / config.get("output_tag", "")
    train_rows = read_jsonl(data_root / supervision / "train.jsonl")
    max_train = config.get("max_train_samples")
    if max_train:
        train_rows = train_rows[: int(max_train) // 2 * 2]
    dataset = SupervisionDataset(train_rows, tokenizer, config["max_length"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    dev_rows = read_jsonl(data_root / supervision / "dev.jsonl")
    max_dev = config.get("max_dev_samples")
    if max_dev:
        dev_rows = dev_rows[: int(max_dev) // 2 * 2]
    history: list[dict[str, Any]] = []
    best_score = (-1.0, -1.0)
    best_state: dict[str, torch.Tensor] | None = None
    optimizer.zero_grad()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss = 0.0
        loader = DataLoader(dataset, batch_sampler=paired_batches(len(dataset), config["seed"] + epoch),
                            collate_fn=lambda values: collate(values, tokenizer.pad_token_id))
        for step, batch in enumerate(loader, 1):
            batch = {key: value.to("cuda") for key, value in batch.items()}
            loss = model(**batch).loss / config["gradient_accumulation_steps"]
            loss.backward()
            total_loss += loss.item() * config["gradient_accumulation_steps"]
            if step % config["gradient_accumulation_steps"] == 0 or step == len(loader):
                optimizer.step()
                optimizer.zero_grad()
        average = total_loss / len(loader)
        dev_predictions = predict_rows(model, tokenizer, dev_rows, supervision, config["max_length"],
                                       min(config["max_new_tokens"], 64))
        dev_metrics = score_predictions(dev_predictions)
        valid_count = sum(row["prediction"].get("is_valid") is True for row in dev_predictions)
        score = (float(dev_metrics["pair_accuracy"] or 0), float(dev_metrics["validity_accuracy"] or 0))
        if score > best_score:
            best_score = score
            get_state = cast(Any, get_peft_model_state_dict)
            best_state = deepcopy(get_state(model))
        history.append({"epoch": epoch, "train_loss": average, "dev_metrics": dev_metrics,
                        "predicted_valid": valid_count, "predicted_invalid": len(dev_predictions) - valid_count})
        print(f"{supervision} epoch {epoch}: loss={average:.4f}, dev={dev_metrics}, valid={valid_count}")
    if best_state is not None:
        set_peft_model_state_dict(model, best_state)
    model_dir = output_root / "models" / supervision
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    model.config.use_cache = True
    model.eval()
    all_metrics: dict[str, Any] = {}
    eval_splits = config.get("eval_splits", ["dev", "test_id", "test_family_ood", "test_length_ood"])
    for split in eval_splits:
        rows = read_jsonl(data_root / supervision / f"{split}.jsonl")
        if split == "dev" and max_dev:
            rows = rows[: int(max_dev) // 2 * 2]
        predictions = predict_rows(model, tokenizer, rows, supervision, config["max_length"],
                                   config["max_new_tokens"])
        prediction_dir = output_root / "model_predictions" / supervision
        prediction_dir.mkdir(parents=True, exist_ok=True)
        (prediction_dir / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n", encoding="utf-8")
        all_metrics[split] = score_predictions(predictions)
        print(supervision, split, all_metrics[split])
    result = {"supervision": supervision, "config": config, "history": history, "metrics": all_metrics}
    result_path = output_root / "model_results" / f"{supervision}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
