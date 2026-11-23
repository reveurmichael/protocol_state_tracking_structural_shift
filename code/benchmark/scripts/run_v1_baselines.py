"""CPU-only validity baselines for protocol_state_tracking_v1 chat data.

Fits event-based baselines on compact_delta/train and evaluates every frozen
split. The interpreter is an oracle validity upper bound and is not a model.
No source dataset or existing output is modified; output directory must be new.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re


SPLITS = ("train", "dev", "test_id", "test_family_ood", "test_length_ood")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def user(row: dict) -> str:
    return "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")


def parse_row(row: dict) -> dict:
    text = user(row)
    protocol_id = re.search(r"^protocol_id:\s*(\S+)", text, re.M).group(1)
    transition_lines = re.findall(r"^\s*(\S+)\s+\+\s+(\S+)\s+->\s+(\S+)\s*$", text, re.M)
    transitions = {(s, e): t for s, e, t in transition_lines}
    trace_block = text.split("TRACE:\n", 1)[1].split("\n\nTASK:", 1)[0]
    events = re.findall(r"^\s*\d+\.\s+(\S+)\s*$", trace_block, re.M)
    label = json.loads(row["messages"][-1]["content"])
    if not events or not transitions:
        raise ValueError(f"Could not parse protocol/trace: {row['trace_id']}")
    return {"trace_id": row["trace_id"], "protocol_id": protocol_id, "events": events,
            "label": label["is_valid"], "first_invalid_step": label["first_invalid_step"],
            "transitions": transitions}


def interpreter(row: dict) -> bool:
    state = re.search(r"^initial_state:\s*(\S+)", user_cache[row["trace_id"]], re.M).group(1)
    for event in row["events"]:
        edge = (state, event)
        if edge not in row["transitions"]:
            return False
        state = row["transitions"][edge]
    return True


def fit_event_labels(rows, width):
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row["events"][-width:])
        grouped[key].append(row["label"])
    return {key: sum(values) * 2 >= len(values) for key, values in grouped.items()}


def score(rows, predictions):
    labels = [r["label"] for r in rows]
    tp = sum(y and p for y, p in zip(labels, predictions))
    tn = sum((not y) and (not p) for y, p in zip(labels, predictions))
    fp = sum((not y) and p for y, p in zip(labels, predictions))
    fn = sum(y and (not p) for y, p in zip(labels, predictions))
    return {"count": len(labels), "accuracy": (tp + tn) / len(labels),
            "valid_recall": tp / (tp + fn) if tp + fn else None,
            "invalid_recall": tn / (tn + fp) if tn + fp else None,
            "false_rejections": fn, "false_accepts": fp,
            "pair_accuracy": pair_score(rows, predictions)}


def pair_score(rows, predictions):
    groups = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        groups[row["trace_id"].rsplit("_", 1)[0]].append((row["label"], prediction))
    complete = [items for items in groups.values() if len(items) == 2]
    return sum(all(label == prediction for label, prediction in items) for items in complete) / len(complete)


def main(args):
    global user_cache
    root = args.data_root / "chat" / "compact_delta"
    data = {split: [parse_row(row) for row in load(root / f"{split}.jsonl")] for split in SPLITS}
    user_cache = {load_row["trace_id"]: user(load_row) for split in SPLITS for load_row in load(root / f"{split}.jsonl")}
    train = data["train"]
    majority = sum(row["label"] for row in train) * 2 >= len(train)
    fitted = {"majority": None, "last_event": fit_event_labels(train, 1),
              "last_two_events": fit_event_labels(train, 2), "event_bigram": fit_event_labels(train, 2)}
    outputs = {}
    prediction_rows = []
    for name, lookup in fitted.items():
        outputs[name] = {}
        for split, rows in data.items():
            predictions = []
            for row in rows:
                key = tuple(row["events"][-(1 if name == "last_event" else 2):]) if name != "majority" else None
                predictions.append(majority if name == "majority" else lookup.get(key, majority))
            metric = score(rows, predictions)
            outputs[name][split] = metric
            prediction_rows.extend({"baseline": name, "split": split, "trace_id": r["trace_id"],
                                    "label": r["label"], "prediction": p, "correct": r["label"] == p}
                                   for r, p in zip(rows, predictions))
    outputs["interpreter"] = {}
    for split, rows in data.items():
        predictions = [interpreter(row) for row in rows]
        outputs["interpreter"][split] = score(rows, predictions)
        prediction_rows.extend({"baseline": "interpreter", "split": split, "trace_id": r["trace_id"],
                                "label": r["label"], "prediction": p, "correct": r["label"] == p}
                               for r, p in zip(rows, predictions))
    args.output_dir.mkdir(parents=False, exist_ok=False)
    (args.output_dir / "baseline_results.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "baseline_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    print(json.dumps(outputs, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("datasets/protocol_state_tracking_v1"))
    parser.add_argument("--output-dir", type=Path, required=True)
    main(parser.parse_args())
