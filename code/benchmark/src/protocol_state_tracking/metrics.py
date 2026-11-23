from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def classification_metrics(labels: list[bool], predictions: list[bool]) -> dict[str, Any]:
    if len(labels) != len(predictions) or not labels:
        raise ValueError("labels and predictions must have equal non-zero length")
    y_true = [int(label) for label in labels]
    y_pred = [int(prediction) for prediction in predictions]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "count": len(labels),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "valid_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "invalid_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "confusion_matrix": matrix.tolist(),
    }
