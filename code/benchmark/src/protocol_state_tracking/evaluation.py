from __future__ import annotations

from collections import defaultdict
from typing import Any


def score_predictions(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    total = len(rows)
    parsed = [row for row in rows if row.get("parse_success")]
    validity = sum(row["prediction"].get("is_valid") == row["label"].get("is_valid") for row in parsed)
    exact = sum(row["prediction"] == row["label"] for row in parsed)
    invalid = [row for row in parsed if not row["label"].get("is_valid") and "first_invalid_step" in row["label"]]
    invalid_step = sum(row["prediction"].get("first_invalid_step") == row["label"].get("first_invalid_step") for row in invalid)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["trace_id"].rsplit("_", 1)[0]].append(row)
    pair_correct = sum(all(item.get("parse_success") and item["prediction"] == item["label"] for item in group) for group in groups.values())
    return {"count": total, "json_valid_rate": len(parsed) / total if total else 0.0,
            "validity_accuracy": validity / len(parsed) if parsed else 0.0,
            "exact_match": exact / len(parsed) if parsed else 0.0,
            "invalid_step_accuracy": invalid_step / len(invalid) if invalid else None,
            "pair_accuracy": pair_correct / len(groups) if groups else 0.0}
