from pathlib import Path

import pytest

from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol


PROJECT_ROOT = Path(__file__).parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "data" / "examples" / "protocol_valid.json"


@pytest.fixture
def interpreter() -> ProtocolInterpreter:
    protocol = Protocol.model_validate_json(PROTOCOL_PATH.read_text(encoding="utf-8"))
    return ProtocolInterpreter(protocol)


def test_valid_sequence(interpreter: ProtocolInterpreter) -> None:
    trace = interpreter.execute(
        events=["OPEN", "ACK", "CLOSE"],
        trace_id="test_valid",
        generator_seed=1,
    )

    assert trace.is_valid is True
    assert trace.states == ["S0", "S1", "S2", "S3"]
    assert trace.first_invalid_step is None


def test_invalid_sequence(interpreter: ProtocolInterpreter) -> None:
    trace = interpreter.execute(
        events=["OPEN", "CLOSE"],
        trace_id="test_invalid",
        generator_seed=2,
    )

    assert trace.is_valid is False
    assert trace.states == ["S0", "S1"]
    assert trace.first_invalid_step == 2
    assert trace.steps[-1].state_after is None


def test_legal_actions(interpreter: ProtocolInterpreter) -> None:
    assert interpreter.legal_actions("S1") == ["ACK"]


def test_unknown_state_is_rejected(interpreter: ProtocolInterpreter) -> None:
    with pytest.raises(ValueError, match="unknown state"):
        interpreter.legal_actions("UNKNOWN")


def test_unknown_event_is_invalid(interpreter: ProtocolInterpreter) -> None:
    trace = interpreter.execute(["UNKNOWN"], "unknown_event", 3)

    assert trace.is_valid is False
    assert trace.first_invalid_step == 1
    assert trace.steps[0].legal_actions == ["OPEN"]


def test_event_after_terminal_state_is_invalid(interpreter: ProtocolInterpreter) -> None:
    trace = interpreter.execute(
        ["OPEN", "ACK", "CLOSE", "OPEN"],
        "after_terminal",
        4,
    )

    assert trace.is_valid is False
    assert trace.first_invalid_step == 4
    assert trace.steps[-1].legal_actions == []


def test_execution_stops_after_first_invalid_event(
    interpreter: ProtocolInterpreter,
) -> None:
    trace = interpreter.execute(
        ["OPEN", "CLOSE", "ACK"],
        "stop_at_error",
        5,
    )

    assert len(trace.steps) == 2
    assert trace.first_invalid_step == 2
    assert trace.events == ["OPEN", "CLOSE", "ACK"]


def test_execution_is_deterministic(interpreter: ProtocolInterpreter) -> None:
    first = interpreter.execute(["OPEN", "ACK"], "repeat", 6)
    second = interpreter.execute(["OPEN", "ACK"], "repeat", 6)

    assert first == second


def test_empty_event_sequence_is_rejected(interpreter: ProtocolInterpreter) -> None:
    with pytest.raises(ValueError, match="events must not be empty"):
        interpreter.execute([], "empty", 7)
