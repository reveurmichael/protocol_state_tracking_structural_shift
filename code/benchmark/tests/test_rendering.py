import json
from pathlib import Path

import pytest

from protocol_state_tracking.formatting import parse_prediction
from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol, Trace
from protocol_state_tracking.rendering import Supervision, render_example


@pytest.fixture
def example_protocol() -> Protocol:
    path = Path(__file__).parents[1] / "data/examples/protocol_valid.json"
    return Protocol.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.fixture
def example_trace(example_protocol: Protocol) -> Trace:
    return ProtocolInterpreter(example_protocol).execute(["OPEN", "ACK", "CLOSE"], "render_test", 1)


def test_formats_share_input_and_targets(example_protocol: Protocol, example_trace: Trace) -> None:
    names: tuple[Supervision, ...] = ("final_answer", "full_snapshot", "compact_delta", "shuffled_delta")
    rows = [render_example(example_protocol, example_trace, name, "dev") for name in names]
    assert len({row["input"] for row in rows}) == 1
    assert json.loads(rows[0]["target"])["is_valid"] is example_trace.is_valid


def test_parser_is_strict() -> None:
    assert parse_prediction('{"is_valid":true}', "final_answer")["is_valid"] is True
    for text in ["```json\n{\"is_valid\":true}\n```", '{"is_valid":true} trailing']:
        try:
            parse_prediction(text, "final_answer")
        except ValueError:
            pass
        else:
            raise AssertionError("invalid JSON was accepted")
