"""Evaluate one Llama adapter on the frozen compact_delta splits, paired by trace_id."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


BASE = "Execute the protocol task. Return exactly one strict JSON object without markdown or explanation."
GUARDED = """Use only transitions explicitly allowed by the protocol.
State equality alone does not make a transition legal. A self-loop is legal only when the protocol explicitly contains the exact mapping (current_state, event) -> current_state.
If that exact mapping does not exist, mark the event as the first invalid event, do not include it in state_changes, and stop.
Keep all other baseline behavior unchanged."""
SPLITS = ("dev", "test_id", "test_family_ood", "test_length_ood")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def chat_text(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def canonical_result(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("result must be a JSON object")
    position_keys = {"first_invalid_step", "first_invalid_event"} & set(value)
    if len(position_keys) != 1:
        raise ValueError("result must contain exactly one invalid-position field")
    position_key = next(iter(position_keys))
    if set(value) != {"is_valid", "state_changes", position_key}:
        raise ValueError("result contains missing or unexpected fields")
    position = value[position_key]
    if (type(value["is_valid"]) is not bool
            or not isinstance(value["state_changes"], list)
            or (position is not None and type(position) is not int)):
        raise ValueError("result fields have invalid types")
    return {
        "is_valid": value["is_valid"],
        "state_changes": value["state_changes"],
        "first_invalid_step": position,
    }


def parse(raw: str) -> tuple[dict[str, Any], bool, bool]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}, False, False
    try:
        return canonical_result(value), True, True
    except ValueError:
        return {}, False, True


def encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def field_consistent(pred: dict[str, Any], label: dict[str, Any], task: dict[str, Any]) -> bool:
    k = pred.get("first_invalid_step")
    expected = len(label.get("state_changes", []))
    if pred.get("is_valid"):
        if k is not None or len(pred.get("state_changes", [])) != expected:
            return False
    elif type(k) is not int or not 1 <= k or len(pred.get("state_changes", [])) != k - 1:
        return False
    user_prompt = task["messages"][-2]["content"]
    initial_match = re.search(r"^initial_state:\s*(\S+)", user_prompt, re.MULTILINE)
    previous = initial_match.group(1) if initial_match else "S0"
    for step, item in enumerate(pred.get("state_changes", []), 1):
        if (not isinstance(item, dict) or set(item) != {"step", "from", "to"}
                or item.get("step") != step or item.get("from") != previous):
            return False
        previous = item["to"]
    return True


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["trace_id"].rsplit("_", 1)[0]].append(row)
    valid = [r for r in rows if r["label"].get("is_valid") is True]
    invalid = [r for r in rows if r["label"].get("is_valid") is False]
    parsed = [r for r in rows if r["parse_success"]]
    return {
        "count": len(rows), "parse_failures": len(rows) - len(parsed),
        "json_syntax_failures": sum(not r["json_syntax_valid"] for r in rows),
        "json_valid_rate": sum(r["json_syntax_valid"] for r in rows) / len(rows) if rows else 0.0,
        "schema_valid_rate": len(parsed) / len(rows) if rows else 0.0,
        "validity_accuracy_all": sum(r["parse_success"] and r["prediction"].get("is_valid") == r["label"].get("is_valid") for r in rows) / len(rows),
        "exact_match_all": sum(r["exact"] for r in rows) / len(rows),
        "trajectory_accuracy_all": sum(r["trajectory_exact"] for r in rows) / len(rows),
        "pair_accuracy": sum(all(x["exact"] for x in group) for group in groups.values()) / len(groups),
        "false_rejections": sum(r["parse_success"] and not r["prediction"].get("is_valid") for r in valid),
        "false_accepts": sum(r["parse_success"] and r["prediction"].get("is_valid") for r in invalid),
        "field_consistency_rate_all": sum(r["field_consistent"] for r in rows) / len(rows),
        "generation_cap_reached": sum(r["cap_reached"] for r in rows),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--data-root", required=True, help="directory containing dev.jsonl and test_*.jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run on the 4090 server.")
    data_root, output_root = Path(args.data_root), Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
                                                quantization_config=quant, device_map="auto",
                                                torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=False, local_files_only=True)
    model.eval()
    summary: dict[str, Any] = {}
    for split in args.splits:
        source = data_root / f"{split}.jsonl"
        rows = [json.loads(x) for x in source.read_text(encoding="utf-8").splitlines() if x.strip()]
        for condition, addendum in (("baseline", ""), ("guarded_loop_only", GUARDED)):
            system = BASE + ("\n\n" + addendum if addendum else "")
            predictions = []
            for i, task in enumerate(rows, 1):
                prompt = chat_text(tokenizer, [{"role": "system", "content": system}, {"role": "user", "content": task["messages"][-2]["content"]}])
                tokens = tokenizer(prompt, return_tensors="pt", truncation=False)
                if tokens["input_ids"].shape[1] > args.max_length:
                    raise RuntimeError(f"{split}/{condition} exceeds max-length at {task['trace_id']}")
                tokens = {k: v.to(model.device) for k, v in tokens.items()}
                with torch.inference_mode():
                    output = model.generate(**tokens, max_new_tokens=args.max_new_tokens,
                                            do_sample=False, num_beams=1, pad_token_id=tokenizer.eos_token_id)
                generated = output[0, tokens["input_ids"].shape[1]:]
                raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
                source_label = json.loads(task["messages"][-1]["content"])
                label = canonical_result(source_label)
                prediction, parsed, json_syntax_valid = parse(raw)
                predictions.append({
                    "trace_id": task["trace_id"], "label": label, "prediction": prediction,
                    "source_label": source_label,
                    "raw_prediction": raw, "parse_success": parsed,
                    "json_syntax_valid": json_syntax_valid,
                    "exact": parsed and encoded(prediction) == encoded(label),
                    "trajectory_exact": parsed and encoded(prediction.get("state_changes")) == encoded(label.get("state_changes")),
                    "field_consistent": parsed and field_consistent(prediction, label, task),
                    "input_tokens": int(tokens["input_ids"].shape[1]), "output_tokens": len(generated),
                    "cap_reached": len(generated) >= args.max_new_tokens,
                })
                if i % 100 == 0 or i == len(rows):
                    print(f"{split}/{condition}: {i}/{len(rows)}")
            dest = output_root / condition
            dest.mkdir(exist_ok=True)
            (dest / f"{split}_predictions.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in predictions) + "\n", encoding="utf-8")
            summary[f"{condition}/{split}"] = score(predictions)
    (output_root / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_root / "run.json").write_text(json.dumps({"model_path": args.model_path, "adapter_path": args.adapter_path,
        "adapter_sha256": sha256(Path(args.adapter_path) / "adapter_model.safetensors"), "data_root": str(data_root),
        "splits": args.splits, "max_length": args.max_length, "max_new_tokens": args.max_new_tokens,
        "label_field_normalization": {"first_invalid_event": "first_invalid_step"},
        "do_sample": False, "complete": True}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
