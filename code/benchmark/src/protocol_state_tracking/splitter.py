from __future__ import annotations

import random
from collections import Counter
from typing import Any

from protocol_state_tracking.models import Protocol, Trace


def split_protocols(
    protocols: list[Protocol],
    seed: int,
    ood_family: str,
    train_ratio: float = 0.7,
    dev_ratio: float = 0.15,
) -> dict[str, set[str]]:
    """Create deterministic, protocol-level ID and family-OOD splits."""
    if train_ratio <= 0 or dev_ratio <= 0 or train_ratio + dev_ratio >= 1:
        raise ValueError("split ratios must be positive and sum to less than 1")

    id_protocols = [p.protocol_id for p in protocols if p.family_id != ood_family]
    ood_protocols = {p.protocol_id for p in protocols if p.family_id == ood_family}
    if not id_protocols or not ood_protocols:
        raise ValueError("both ID and OOD protocol groups must be non-empty")

    random.Random(seed).shuffle(id_protocols)
    count = len(id_protocols)
    train_end = max(1, int(count * train_ratio))
    dev_end = min(count - 1, train_end + max(1, int(count * dev_ratio)))
    return {
        "train": set(id_protocols[:train_end]),
        "dev": set(id_protocols[train_end:dev_end]),
        "test_id": set(id_protocols[dev_end:]),
        "test_family_ood": ood_protocols,
    }


def assign_traces(
    traces: list[Trace],
    protocol_splits: dict[str, set[str]],
    train_max_length: int,
) -> dict[str, list[Trace]]:
    """Assign complete pairs using protocol ownership and input length."""
    ownership = {
        protocol_id: split
        for split, protocol_ids in protocol_splits.items()
        for protocol_id in protocol_ids
    }
    outputs: dict[str, list[Trace]] = {
        "train": [],
        "dev": [],
        "test_id": [],
        "test_family_ood": [],
        "test_length_ood": [],
    }
    for trace in traces:
        split = ownership.get(trace.protocol_id)
        if split is None:
            raise ValueError(f"trace references an unassigned protocol: {trace.protocol_id}")
        if split == "train" and len(trace.events) > train_max_length:
            continue
        outputs[split].append(trace)
        if split == "test_family_ood" and len(trace.events) > train_max_length:
            outputs["test_length_ood"].append(trace)
    return outputs


def audit_splits(
    splits: dict[str, list[Trace]],
    protocol_splits: dict[str, set[str]],
) -> dict[str, Any]:
    """Report protocol overlap, broken pairs, labels, and lengths."""
    core_names = ("train", "dev", "test_id", "test_family_ood")
    overlaps: list[str] = []
    for index, left in enumerate(core_names):
        for right in core_names[index + 1 :]:
            shared = protocol_splits[left] & protocol_splits[right]
            overlaps.extend(f"{protocol_id}: {left}/{right}" for protocol_id in shared)

    trace_owner = {
        trace.trace_id: split
        for split in core_names
        for trace in splits[split]
    }
    broken_pairs = [
        trace.trace_id
        for split in core_names
        for trace in splits[split]
        if trace.paired_trace_id is None or trace_owner.get(trace.paired_trace_id) != split
    ]
    split_stats = {}
    for name, traces in splits.items():
        split_stats[name] = {
            "traces": len(traces),
            "protocols": len({trace.protocol_id for trace in traces}),
            "valid": sum(trace.is_valid for trace in traces),
            "invalid": sum(not trace.is_valid for trace in traces),
            "input_lengths": dict(sorted(Counter(len(trace.events) for trace in traces).items())),
        }
    return {
        "protocol_overlap_count": len(overlaps),
        "protocol_overlaps": overlaps,
        "broken_pair_count": len(broken_pairs),
        "broken_pairs": broken_pairs,
        "splits": split_stats,
    }
