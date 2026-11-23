from copy import deepcopy

import pytest

from protocol_state_tracking.generator import ProtocolGenerator
from protocol_state_tracking.models import Protocol
from protocol_state_tracking.trace_generator import TraceGenerator


@pytest.fixture
def retry_protocol() -> Protocol:
    return ProtocolGenerator(100, min_states=5, max_states=5).generate(
        "p_retry",
        "retry_loop",
    )


def test_same_seed_produces_same_valid_trace(retry_protocol: Protocol) -> None:
    first = TraceGenerator(retry_protocol, 200).generate_valid("trace", 8)
    second = TraceGenerator(retry_protocol, 200).generate_valid("trace", 8)

    assert first == second


def test_valid_trace_is_labeled_valid(retry_protocol: Protocol) -> None:
    trace = TraceGenerator(retry_protocol, 201).generate_valid("valid", 8)

    assert trace.is_valid is True
    assert trace.first_invalid_step is None
    assert all(step.is_valid for step in trace.steps)


def test_invalid_trace_has_first_error(retry_protocol: Protocol) -> None:
    trace = TraceGenerator(retry_protocol, 202).generate_invalid("invalid", 8)

    assert trace.is_valid is False
    assert trace.first_invalid_step is not None
    assert trace.steps[-1].is_valid is False
    assert len(trace.steps) == trace.first_invalid_step


def test_state_chain_is_consistent(retry_protocol: Protocol) -> None:
    trace = TraceGenerator(retry_protocol, 203).generate_valid("chain", 8)

    for index, step in enumerate(trace.steps):
        assert step.state_before == trace.states[index]
        assert step.state_after == trace.states[index + 1]


def test_generator_does_not_modify_protocol(retry_protocol: Protocol) -> None:
    before = deepcopy(retry_protocol)

    TraceGenerator(retry_protocol, 204).generate_invalid("immutable", 8)

    assert retry_protocol == before


def test_nonpositive_target_length_is_rejected(retry_protocol: Protocol) -> None:
    generator = TraceGenerator(retry_protocol, 205)

    with pytest.raises(ValueError, match="target_length must be at least 1"):
        generator.generate_valid("empty", 0)


def test_linear_trace_stops_at_terminal_state() -> None:
    protocol = ProtocolGenerator(300, min_states=4, max_states=4).generate(
        "p_linear",
        "linear",
    )
    trace = TraceGenerator(protocol, 301).generate_valid("linear", 16)

    assert trace.states[-1] == protocol.terminal_states[0]
    assert len(trace.events) == 3
