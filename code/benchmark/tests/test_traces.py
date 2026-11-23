from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from protocol_state_tracking.models import Trace, TraceStep


def test_valid_trace_step_is_accepted() -> None:
    trace_step = TraceStep(
        step=1,
        event="OPEN",
        state_before="S0",
        state_after="S1",
        legal_actions=["OPEN"],
        is_valid=True,
    )

    assert trace_step.state_after == "S1"


def test_valid_step_without_state_after_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="valid step must contain state_after",
    ):
        TraceStep(
            step=1,
            event="OPEN",
            state_before="S0",
            state_after=None,
            legal_actions=["OPEN"],
            is_valid=True,
        )


def test_invalid_event_in_legal_actions_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="invalid event must not be included",
    ):
        TraceStep(
            step=1,
            event="CLOSE",
            state_before="S0",
            state_after=None,
            legal_actions=["CLOSE"],
            is_valid=False,
        )


@pytest.fixture
def valid_trace_data() -> dict[str, Any]:
    return {
        "trace_id": "p_0001_t_001",
        "protocol_id": "p_0001",
        "initial_state": "S0",
        "events": ["OPEN", "ACK", "CLOSE"],
        "states": ["S0", "S1", "S2", "S3"],
        "steps": [
            {
                "step": 1,
                "event": "OPEN",
                "state_before": "S0",
                "state_after": "S1",
                "legal_actions": ["OPEN"],
                "is_valid": True,
            },
            {
                "step": 2,
                "event": "ACK",
                "state_before": "S1",
                "state_after": "S2",
                "legal_actions": ["ACK"],
                "is_valid": True,
            },
            {
                "step": 3,
                "event": "CLOSE",
                "state_before": "S2",
                "state_after": "S3",
                "legal_actions": ["CLOSE"],
                "is_valid": True,
            },
        ],
        "is_valid": True,
        "first_invalid_step": None,
        "generator_seed": 2026080802,
    }


@pytest.fixture
def invalid_trace_data() -> dict[str, Any]:
    return {
        "trace_id": "p_0001_t_002",
        "protocol_id": "p_0001",
        "initial_state": "S0",
        "events": ["OPEN", "CLOSE"],
        "states": ["S0", "S1"],
        "steps": [
            {
                "step": 1,
                "event": "OPEN",
                "state_before": "S0",
                "state_after": "S1",
                "legal_actions": ["OPEN"],
                "is_valid": True,
            },
            {
                "step": 2,
                "event": "CLOSE",
                "state_before": "S1",
                "state_after": None,
                "legal_actions": ["ACK"],
                "is_valid": False,
            },
        ],
        "is_valid": False,
        "first_invalid_step": 2,
        "generator_seed": 2026080803,
    }


def test_valid_trace_is_accepted(valid_trace_data: dict[str, Any]) -> None:
    trace = Trace.model_validate(valid_trace_data)

    assert trace.is_valid is True
    assert trace.states[-1] == "S3"
    assert trace.first_invalid_step is None


def test_invalid_trace_is_accepted(invalid_trace_data: dict[str, Any]) -> None:
    trace = Trace.model_validate(invalid_trace_data)

    assert trace.is_valid is False
    assert trace.first_invalid_step == 2
    assert trace.steps[-1].state_after is None


def test_valid_trace_with_first_invalid_step_is_rejected(
    valid_trace_data: dict[str, Any],
) -> None:
    data = deepcopy(valid_trace_data)
    data["first_invalid_step"] = 2

    with pytest.raises(
        ValidationError,
        match="valid trace must not contain first_invalid_step",
    ):
        Trace.model_validate(data)


def test_invalid_trace_without_first_invalid_step_is_rejected(
    invalid_trace_data: dict[str, Any],
) -> None:
    data = deepcopy(invalid_trace_data)
    data["first_invalid_step"] = None

    with pytest.raises(
        ValidationError,
        match="invalid trace must contain first_invalid_step",
    ):
        Trace.model_validate(data)


def test_valid_trace_with_wrong_state_count_is_rejected(
    valid_trace_data: dict[str, Any],
) -> None:
    data = deepcopy(valid_trace_data)
    data["states"] = ["S0", "S1", "S2"]

    with pytest.raises(ValidationError):
        Trace.model_validate(data)


def test_nonconsecutive_step_numbers_are_rejected(
    valid_trace_data: dict[str, Any],
) -> None:
    data = deepcopy(valid_trace_data)
    data["steps"][1]["step"] = 3

    with pytest.raises(
        ValidationError,
        match="step numbers must be consecutive",
    ):
        Trace.model_validate(data)
