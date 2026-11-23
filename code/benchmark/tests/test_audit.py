from copy import deepcopy

import pytest

from protocol_state_tracking.audit import DatasetAuditor
from protocol_state_tracking.generator import ProtocolGenerator
from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol, Trace


@pytest.fixture
def audit_data() -> tuple[list[Protocol], list[Trace]]:
    protocol = ProtocolGenerator(500, min_states=4, max_states=4).generate(
        "p_audit", "linear"
    )
    interpreter = ProtocolInterpreter(protocol)
    valid = interpreter.execute(protocol.events, "t_valid", 1)
    invalid = interpreter.execute([protocol.events[-1]], "t_invalid", 2)
    return [protocol], [valid, invalid]


def test_clean_data_has_no_id_errors(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data

    assert DatasetAuditor(protocols, traces).validate_ids(2) == []


def test_duplicate_protocol_id_is_detected(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    errors = DatasetAuditor([protocols[0], deepcopy(protocols[0])], traces).validate_ids()

    assert any("duplicate protocol_id" in error for error in errors)


def test_duplicate_trace_id_is_detected(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    errors = DatasetAuditor(protocols, [traces[0], deepcopy(traces[0])]).validate_ids()

    assert any("duplicate trace_id" in error for error in errors)


def test_missing_protocol_reference_is_detected(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    changed = traces[0].model_copy(update={"protocol_id": "missing"})
    errors = DatasetAuditor(protocols, [changed]).validate_ids()

    assert any("references missing protocol" in error for error in errors)


def test_initial_state_mismatch_is_detected(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    changed = traces[0].model_copy(update={"initial_state": "S9"})
    errors = DatasetAuditor(protocols, [changed]).validate_ids()

    assert any("does not match protocol initial_state" in error for error in errors)


def test_clean_trace_replay_matches(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data

    assert DatasetAuditor(protocols, traces).replay_traces() == []


def test_tampered_trace_is_detected(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    changed = traces[0].model_copy(update={"states": ["S0", "S9", "S2", "S3"]})
    mismatches = DatasetAuditor(protocols, [changed]).replay_traces()

    assert any(item["field"] == "states" for item in mismatches)


def test_duplicate_content_is_counted(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    duplicate = traces[0].model_copy(update={"trace_id": "t_duplicate", "generator_seed": 99})
    content_counts, event_counts = DatasetAuditor(
        protocols, [traces[0], duplicate]
    ).duplicate_counts()

    assert max(content_counts.values()) == 2
    assert max(event_counts.values()) == 2


def test_summary_reports_labels_and_first_error(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    summary = DatasetAuditor(protocols, traces).summarize(2)

    assert summary["valid_count"] == 1
    assert summary["invalid_count"] == 1
    assert summary["first_invalid_step_distribution"] == {1: 1}


def test_balanced_manual_sample(
    audit_data: tuple[list[Protocol], list[Trace]],
) -> None:
    protocols, traces = audit_data
    sample = DatasetAuditor(protocols, traces).manual_sample(1, 10)

    assert len(sample) == 2
    assert sum(trace.is_valid for trace in sample) == 1
