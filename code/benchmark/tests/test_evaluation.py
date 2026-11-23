from protocol_state_tracking.evaluation import score_predictions
from protocol_state_tracking.local_training import paired_batches


def test_score_predictions() -> None:
    rows = [{"trace_id": "p_pair_valid", "label": {"is_valid": True}, "prediction": {"is_valid": True}, "parse_success": True},
            {"trace_id": "p_pair_invalid", "label": {"is_valid": False, "first_invalid_step": 2}, "prediction": {"is_valid": False, "first_invalid_step": 2}, "parse_success": True}]
    result = score_predictions(rows)
    assert result["validity_accuracy"] == 1.0
    assert result["pair_accuracy"] == 1.0


def test_paired_batches_keep_adjacent_examples_together() -> None:
    batches = paired_batches(6, seed=42)
    assert sorted(batches) == [[0, 1], [2, 3], [4, 5]]
