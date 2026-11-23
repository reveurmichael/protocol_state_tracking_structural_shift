from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from protocol_state_tracking.models import Protocol


@pytest.fixture
def valid_protocol_data() -> dict[str, Any]:
    return {
        "protocol_id": "p_0001",
        "family_id": "linear",
        "states": ["S0", "S1", "S2", "S3"],
        "initial_state": "S0",
        "terminal_states": ["S3"],
        "events": ["OPEN", "ACK", "CLOSE"],
        "transitions": [
            {"source": "S0", "event": "OPEN", "target": "S1"},
            {"source": "S1", "event": "ACK", "target": "S2"},
            {"source": "S2", "event": "CLOSE", "target": "S3"},
        ],
        "motifs": ["linear"],
        "generator_seed": 2026080801,
    }


def test_valid_protocol_is_accepted(valid_protocol_data: dict[str, Any]) -> None:
    protocol = Protocol.model_validate(valid_protocol_data)

    assert protocol.initial_state == "S0"
    assert protocol.terminal_states == ["S3"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("states", ["S0", "S0", "S2", "S3"]),
        ("events", ["OPEN", "OPEN", "CLOSE"]),
        ("terminal_states", ["S3", "S3"]),
    ],
)
def test_duplicate_names_are_rejected(
    valid_protocol_data: dict[str, Any], field: str, value: list[str]
) -> None:
    data = deepcopy(valid_protocol_data)
    data[field] = value

    with pytest.raises(ValidationError):
        Protocol.model_validate(data)


def test_unknown_initial_state_is_rejected(valid_protocol_data: dict[str, Any]) -> None:
    data = deepcopy(valid_protocol_data)
    data["initial_state"] = "UNKNOWN"

    with pytest.raises(ValidationError, match="initial_state"):
        Protocol.model_validate(data)


@pytest.mark.parametrize(
    ("transition_field", "unknown_value", "message"),
    [
        ("source", "UNKNOWN", "source is unknown"),
        ("target", "UNKNOWN", "target is unknown"),
        ("event", "UNKNOWN", "event is unknown"),
    ],
)
def test_unknown_transition_references_are_rejected(
    valid_protocol_data: dict[str, Any],
    transition_field: str,
    unknown_value: str,
    message: str,
) -> None:
    data = deepcopy(valid_protocol_data)
    data["transitions"][0][transition_field] = unknown_value

    with pytest.raises(ValidationError, match=message):
        Protocol.model_validate(data)


def test_duplicate_transition_key_is_rejected(valid_protocol_data: dict[str, Any]) -> None:
    data = deepcopy(valid_protocol_data)
    data["transitions"].append(
        {"source": "S0", "event": "OPEN", "target": "S2"}
    )

    with pytest.raises(ValidationError, match="duplicate deterministic transition"):
        Protocol.model_validate(data)


def test_extra_fields_are_rejected(valid_protocol_data: dict[str, Any]) -> None:
    data = deepcopy(valid_protocol_data)
    data["unexpected"] = True

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Protocol.model_validate(data)
