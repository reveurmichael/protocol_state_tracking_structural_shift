from protocol_state_tracking.metrics import classification_metrics


def test_classification_metrics() -> None:
    metrics = classification_metrics([True, False, True, False], [True, True, True, False])

    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]

