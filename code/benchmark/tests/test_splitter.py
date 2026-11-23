from protocol_state_tracking.generator import ProtocolGenerator
from protocol_state_tracking.models import Protocol, Trace
from protocol_state_tracking.splitter import assign_traces, audit_splits, split_protocols
from protocol_state_tracking.trace_generator import TraceGenerator


def make_data() -> tuple[list[Protocol], list[Trace]]:
    protocols = []
    traces = []
    motifs = ["linear", "branch_merge", "retry_loop"] * 4
    for index, motif in enumerate(motifs):
        protocol = ProtocolGenerator(700 + index, 5, 5).generate(f"p_{index}", motif)
        protocols.append(protocol)
        valid, invalid = TraceGenerator(protocol, 800 + index).generate_pair(
            f"p_{index}_pair", 8, 0
        )
        traces.extend([valid, invalid])
    return protocols, traces


def test_protocol_splits_are_disjoint_and_deterministic() -> None:
    protocols, _ = make_data()
    first = split_protocols(protocols, 1, "retry_loop")
    second = split_protocols(protocols, 1, "retry_loop")

    assert first == second
    names = list(first)
    assert all(
        not first[left] & first[right]
        for index, left in enumerate(names)
        for right in names[index + 1 :]
    )


def test_family_ood_contains_only_held_out_family() -> None:
    protocols, _ = make_data()
    splits = split_protocols(protocols, 1, "retry_loop")
    family = {protocol.protocol_id: protocol.family_id for protocol in protocols}

    assert {family[protocol_id] for protocol_id in splits["test_family_ood"]} == {
        "retry_loop"
    }


def test_trace_pairs_stay_together() -> None:
    protocols, traces = make_data()
    protocol_splits = split_protocols(protocols, 1, "retry_loop")
    splits = assign_traces(traces, protocol_splits, 3)
    summary = audit_splits(splits, protocol_splits)

    assert summary["protocol_overlap_count"] == 0
    assert summary["broken_pair_count"] == 0


def test_length_ood_exceeds_threshold() -> None:
    protocols, traces = make_data()
    protocol_splits = split_protocols(protocols, 1, "retry_loop")
    splits = assign_traces(traces, protocol_splits, 3)

    assert splits["test_length_ood"]
    assert all(len(trace.events) > 3 for trace in splits["test_length_ood"])
    assert all(len(trace.events) <= 3 for trace in splits["train"])
