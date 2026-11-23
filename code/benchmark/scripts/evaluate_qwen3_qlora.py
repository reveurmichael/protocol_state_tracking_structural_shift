from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from protocol_state_tracking.evaluation import score_predictions
from protocol_state_tracking.formatting import parse_prediction


def read_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if limit is None else rows[:limit]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3 with an optional QLoRA adapter; omit adapter for base zero-shot"
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="PEFT adapter directory; omit to evaluate the base model zero-shot",
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--supervision",
        choices=["final_answer", "full_snapshot", "compact_delta", "shuffled_delta"],
        default="final_answer",
        help="Output schema used by the dataset and parser",
    )
    parser.add_argument(
        "--splits", nargs="+",
        default=["dev", "test_id", "test_family_ood", "test_length_ood"],
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        quantization_config=quantization,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = (
        PeftModel.from_pretrained(base_model, args.adapter_path, is_trainable=False)
        if args.adapter_path
        else base_model
    )
    model.eval()
    model.config.use_cache = True

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, Any] = {}

    for split in args.splits:
        rows = read_jsonl(data_root / f"{split}.jsonl", args.max_samples)
        predictions: list[dict[str, Any]] = []
        for index, row in enumerate(rows, 1):
            messages = row["messages"][:-1]
            label = json.loads(row["messages"][-1]["content"])
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=args.max_length
            ).to(model.device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = output[0, inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
            try:
                prediction = parse_prediction(raw, args.supervision)
                parse_success = True
            except ValueError:
                prediction = {}
                parse_success = False
            predictions.append(
                {
                    "trace_id": row["trace_id"],
                    "protocol_id": row["protocol_id"],
                    "label": label,
                    "raw_prediction": raw,
                    "prediction": prediction,
                    "parse_success": parse_success,
                }
            )
            if index % 20 == 0 or index == len(rows):
                print(f"{split}: {index}/{len(rows)}")

        prediction_path = output_dir / f"{split}_predictions.jsonl"
        prediction_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
            encoding="utf-8",
        )
        metrics = score_predictions(predictions)
        all_metrics[split] = metrics
        print(f"{split}: {json.dumps(metrics, ensure_ascii=False)}")

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "run.json").write_text(
        json.dumps(
            {
                "model_path": args.model_path,
                "adapter_path": args.adapter_path,
                "data_root": str(data_root),
                "supervision": args.supervision,
                "splits": args.splits,
                "max_length": args.max_length,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
