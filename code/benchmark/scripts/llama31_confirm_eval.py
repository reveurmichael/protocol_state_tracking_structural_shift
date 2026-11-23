"""Paired baseline/guarded evaluation for a Llama-compatible QLoRA adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import peft
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


BASE = "Execute the protocol task. Return exactly one strict JSON object without markdown or explanation."
GUARDED = """Use only transitions explicitly allowed by the protocol.
State equality alone does not make a transition legal. A self-loop is legal only when the protocol explicitly contains the exact mapping (current_state, event) -> current_state.
If that exact mapping does not exist, mark the event as the first invalid event, do not include it in state_changes, and stop.
Keep all other baseline behavior unchanged."""


def digest(path: Path) -> str:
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


def encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def replay(task: dict[str, Any]) -> dict[str, Any]:
    mapping = {(t["source"], t["event"]): t["target"] for t in task["protocol"]["transitions"]}
    state, changes = task["protocol"]["initial_state"], []
    for step, event in enumerate(task["events"], 1):
        if (state, event) not in mapping:
            return {"is_valid": False, "state_changes": changes, "first_invalid_step": step}
        target = mapping[(state, event)]
        changes.append({"step": step, "from": state, "to": target})
        state = target
    return {"is_valid": True, "state_changes": changes, "first_invalid_step": None}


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


def field_consistent(pred: dict[str, Any], task: dict[str, Any]) -> bool:
    n = len(task["events"])
    k = pred.get("first_invalid_step")
    if pred.get("is_valid"):
        if k is not None or len(pred.get("state_changes", [])) != n:
            return False
    else:
        if type(k) is not int or not 1 <= k <= n or len(pred.get("state_changes", [])) != k - 1:
            return False
    previous = task["protocol"]["initial_state"]
    for step, item in enumerate(pred.get("state_changes", []), 1):
        if (not isinstance(item, dict) or set(item) != {"step", "from", "to"}
                or item.get("step") != step or item.get("from") != previous
                or not isinstance(item.get("to"), str)):
            return False
        previous = item["to"]
    return True


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    valid = [r for r in rows if r["label"]["is_valid"]]
    invalid = [r for r in rows if not r["label"]["is_valid"]]
    fr = sum(r["parse_success"] and not r["prediction"]["is_valid"] for r in valid)
    fa = sum(r["parse_success"] and r["prediction"]["is_valid"] for r in invalid)
    return {
        "count": len(rows), "parse_failures": sum(not r["parse_success"] for r in rows),
        "json_syntax_failures": sum(not r["json_syntax_valid"] for r in rows),
        "json_valid_rate": sum(r["json_syntax_valid"] for r in rows) / len(rows),
        "schema_valid_rate": sum(r["parse_success"] for r in rows) / len(rows),
        "validity_accuracy_all": sum(r["parse_success"] and r["prediction"]["is_valid"] == r["label"]["is_valid"] for r in rows) / len(rows),
        "exact_match_all": sum(r["exact"] for r in rows) / len(rows),
        "trajectory_accuracy_all": sum(r["trajectory_exact"] for r in rows) / len(rows),
        "pair_accuracy": sum(all(r["exact"] for r in group) for group in pairs.values()) / len(pairs),
        "false_rejections": fr, "false_rejection_rate": fr / len(valid),
        "false_accepts": fa, "false_acceptance_rate": fa / len(invalid),
        "field_consistency_rate_all": sum(r["field_consistent"] for r in rows) / len(rows),
        "generation_cap_reached": sum(r["cap_reached"] for r in rows),
    }


def run_condition(args: argparse.Namespace, condition: str) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    out_dir = Path(args.output_dir) / condition
    out_dir.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    system = BASE if condition == "baseline" else BASE + "\n\n" + GUARDED
    prompts = []
    for task in rows:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": task["user_prompt"]}]
        text = chat_text(tokenizer, messages)
        tokenized = tokenizer(text, return_tensors="pt", truncation=False)
        if tokenized["input_ids"].shape[1] > args.max_length:
            raise RuntimeError(f"{condition} exceeds max-length at {task['trace_id']}")
        prompts.append(tokenized)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
                                                quantization_config=quant, device_map="auto",
                                                torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=False, local_files_only=True)
    model.eval()
    predictions = []
    for i, (task, tokenized) in enumerate(zip(rows, prompts), 1):
        tokenized = {k: v.to(model.device) for k, v in tokenized.items()}
        with torch.inference_mode():
            output = model.generate(**tokenized, max_new_tokens=args.max_new_tokens,
                                    do_sample=False, num_beams=1,
                                    pad_token_id=tokenizer.eos_token_id)
        generated = output[0, tokenized["input_ids"].shape[1]:]
        raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
        prediction, parsed, json_syntax_valid = parse(raw)
        source_label = task["label"]
        label = canonical_result(source_label)
        predictions.append({
            "trace_id": task["trace_id"], "pair_id": task["pair_id"], "label": label,
            "source_label": source_label,
            "prediction": prediction, "raw_prediction": raw, "parse_success": parsed,
            "json_syntax_valid": json_syntax_valid,
            "exact": parsed and encoded(prediction) == encoded(label),
            "trajectory_exact": parsed and encoded(prediction.get("state_changes")) == encoded(label["state_changes"]),
            "field_consistent": parsed and field_consistent(prediction, task),
            "cap_reached": len(generated) >= args.max_new_tokens,
            "input_tokens": int(tokenized["input_ids"].shape[1]), "output_tokens": len(generated),
            "replay_exact": encoded(replay(task)) == encoded(label),
        })
        if i % 20 == 0 or i == len(rows):
            print(f"{condition}: {i}/{len(rows)}")
    (out_dir / "predictions.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in predictions) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(score(predictions), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "run.json").write_text(json.dumps({"condition": condition, "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path), "adapter_sha256": digest(Path(args.adapter_path) / "adapter_model.safetensors"),
        "data": str(args.data), "script": str(Path(__file__).resolve()),
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens, "do_sample": False, "system_prompt": system,
        "label_field_normalization": {"first_invalid_event": "first_invalid_step"},
        "count": len(predictions), "complete": True}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return predictions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-samples", type=int, default=None)
    args = p.parse_args()
    baseline = run_condition(args, "baseline")
    guarded = run_condition(args, "guarded_loop_only")
    left = {r["trace_id"]: r for r in baseline}
    switches = Counter()
    for row in guarded:
        old = left[row["trace_id"]]
        switches[("fixed" if not old["exact"] and row["exact"] else
                  "regressed" if old["exact"] and not row["exact"] else
                  "both_correct" if old["exact"] else "both_wrong")] += 1
    summary = {"baseline": score(baseline), "guarded_loop_only": score(guarded),
               "exact_match_switches": dict(switches), "count": len(baseline)}
    Path(args.output_dir, "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
