from __future__ import annotations

import json
import random
from collections import Counter
from statistics import mean, median
from typing import Any

from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol, Trace


class DatasetAuditor:
    """Audit protocol and trace datasets without modifying them."""

    def __init__(self, protocols: list[Protocol], traces: list[Trace]) -> None:
        self.protocols = protocols
        self.traces = traces
        self.protocol_counts = Counter(protocol.protocol_id for protocol in protocols)
        self.trace_counts = Counter(trace.trace_id for trace in traces)
        self.protocol_map = {protocol.protocol_id: protocol for protocol in protocols}

    def validate_ids(self, expected_traces_per_protocol: int | None = None) -> list[str]:
        errors = [
            f"duplicate protocol_id: {protocol_id}"
            for protocol_id, count in self.protocol_counts.items()
            if count > 1
        ]
        errors.extend(
            f"duplicate trace_id: {trace_id}"
            for trace_id, count in self.trace_counts.items()
            if count > 1
        )

        traces_by_protocol = Counter(trace.protocol_id for trace in self.traces)
        for trace in self.traces:
            protocol = self.protocol_map.get(trace.protocol_id)
            if protocol is None:
                errors.append(
                    f"trace {trace.trace_id} references missing protocol {trace.protocol_id}"
                )
            elif trace.initial_state != protocol.initial_state:
                errors.append(
                    f"trace {trace.trace_id} initial_state {trace.initial_state} "
                    f"does not match protocol initial_state {protocol.initial_state}"
                )

        if expected_traces_per_protocol is not None:
            for protocol_id in self.protocol_map:
                actual = traces_by_protocol[protocol_id]
                if actual != expected_traces_per_protocol:
                    errors.append(
                        f"protocol {protocol_id} has {actual} traces; "
                        f"expected {expected_traces_per_protocol}"
                    )
        return errors

    def replay_traces(self) -> list[dict[str, Any]]:
        mismatches: list[dict[str, Any]] = []
        for trace in self.traces:
            protocol = self.protocol_map.get(trace.protocol_id)
            if protocol is None:
                continue

            replayed = ProtocolInterpreter(protocol).execute(
                trace.events,
                trace.trace_id,
                trace.generator_seed,
            )
            saved = trace.model_dump(
                mode="json", exclude={"paired_trace_id", "target_length"}
            )
            replay = replayed.model_dump(
                mode="json", exclude={"paired_trace_id", "target_length"}
            )
            for field in saved:
                if saved[field] != replay[field]:
                    mismatches.append(
                        {
                            "trace_id": trace.trace_id,
                            "field": field,
                            "saved": saved[field],
                            "replayed": replay[field],
                        }
                    )
        return mismatches

    def duplicate_counts(self) -> tuple[Counter[str], Counter[str]]:
        content_signatures: Counter[str] = Counter()
        event_signatures: Counter[str] = Counter()
        for trace in self.traces:
            content = trace.model_dump(mode="json", exclude={"trace_id", "generator_seed"})
            content_signatures[json.dumps(content, sort_keys=True)] += 1
            event_signatures[
                json.dumps([trace.protocol_id, trace.events], sort_keys=True)
            ] += 1
        return content_signatures, event_signatures

    def trace_rows(self, replay_mismatches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        mismatched_ids = {item["trace_id"] for item in replay_mismatches}
        content_signatures, _ = self.duplicate_counts()
        rows: list[dict[str, Any]] = []
        for trace in self.traces:
            protocol = self.protocol_map.get(trace.protocol_id)
            content = trace.model_dump(mode="json", exclude={"trace_id", "generator_seed"})
            signature = json.dumps(content, sort_keys=True)
            invalid_event = (
                trace.steps[-1].event if not trace.is_valid and trace.steps else ""
            )
            rows.append(
                {
                    "trace_id": trace.trace_id,
                    "protocol_id": trace.protocol_id,
                    "family_id": protocol.family_id if protocol else "MISSING",
                    "is_valid": trace.is_valid,
                    "event_count": len(trace.events),
                    "input_length": len(trace.events),
                    "executed_step_count": len(trace.steps),
                    "first_invalid_step": trace.first_invalid_step or "",
                    "invalid_event": invalid_event,
                    "final_recorded_state": trace.states[-1],
                    "replay_matches": trace.trace_id not in mismatched_ids,
                    "duplicate_count": content_signatures[signature],
                    "generator_seed": trace.generator_seed,
                    "paired_trace_id": trace.paired_trace_id or "",
                    "target_length": trace.target_length,
                }
            )
        return rows

    def summarize(self, expected_traces_per_protocol: int | None = None) -> dict[str, Any]:
        id_errors = self.validate_ids(expected_traces_per_protocol)
        replay_mismatches = self.replay_traces()
        content_signatures, event_signatures = self.duplicate_counts()
        valid = [trace for trace in self.traces if trace.is_valid]
        invalid = [trace for trace in self.traces if not trace.is_valid]
        family_by_protocol = {
            protocol.protocol_id: protocol.family_id for protocol in self.protocols
        }

        event_total: Counter[str] = Counter()
        event_invalid: Counter[str] = Counter()
        for trace in self.traces:
            for step in trace.steps:
                event_total[step.event] += 1
                if not step.is_valid:
                    event_invalid[step.event] += 1

        event_statistics = {
            event: {
                "total": total,
                "invalid": event_invalid[event],
                "invalid_rate": round(event_invalid[event] / total, 6),
            }
            for event, total in sorted(event_total.items())
        }
        warnings: list[str] = []
        if any(item["invalid_rate"] >= 0.95 and item["total"] >= 10 for item in event_statistics.values()):
            warnings.append("at least one frequent event is almost always invalid")
        unknown_count = event_invalid["UNKNOWN_EVENT"]
        if unknown_count:
            warnings.append("UNKNOWN_EVENT appears in invalid samples")

        pair_errors = self._pair_errors()

        return {
            "protocol_count": len(self.protocols),
            "trace_count": len(self.traces),
            "valid_count": len(valid),
            "invalid_count": len(invalid),
            "id_reference_error_count": len(id_errors),
            "id_reference_errors": id_errors,
            "replay_mismatch_count": len(replay_mismatches),
            "replay_mismatches": replay_mismatches,
            "duplicate_trace_extra_count": sum(count - 1 for count in content_signatures.values()),
            "duplicate_event_sequence_extra_count": sum(
                count - 1 for count in event_signatures.values()
            ),
            "unknown_event_invalid_count": unknown_count,
            "length_by_label": {
                "valid": self._length_summary(valid),
                "invalid": self._length_summary(invalid),
            },
            "first_invalid_step_distribution": dict(
                sorted(Counter(trace.first_invalid_step for trace in invalid).items())
            ),
            "family_distribution": dict(
                sorted(Counter(family_by_protocol.get(trace.protocol_id, "MISSING") for trace in self.traces).items())
            ),
            "event_statistics": event_statistics,
            "warnings": warnings,
            "pair_error_count": len(pair_errors),
            "pair_errors": pair_errors,
        }

    def _pair_errors(self) -> list[str]:
        errors: list[str] = []
        by_id = {trace.trace_id: trace for trace in self.traces}
        for trace in self.traces:
            if trace.paired_trace_id is None:
                errors.append(f"trace {trace.trace_id} has no paired_trace_id")
                continue
            pair = by_id.get(trace.paired_trace_id)
            if pair is None:
                errors.append(f"trace {trace.trace_id} references missing pair {trace.paired_trace_id}")
                continue
            if pair.paired_trace_id != trace.trace_id:
                errors.append(f"pair link is not mutual for {trace.trace_id}")
            if pair.protocol_id != trace.protocol_id:
                errors.append(f"pair protocol mismatch for {trace.trace_id}")
            if pair.target_length != trace.target_length:
                errors.append(f"pair target lengths differ for {trace.trace_id}")
            if pair.is_valid == trace.is_valid:
                errors.append(f"pair labels are not opposite for {trace.trace_id}")
            if len(pair.events) != len(trace.events):
                errors.append(f"pair input lengths differ for {trace.trace_id}")
            differences = sum(left != right for left, right in zip(trace.events, pair.events))
            if differences != 1:
                errors.append(f"pair event difference is {differences} for {trace.trace_id}")
            elif not trace.is_valid:
                difference_step = next(
                    index + 1
                    for index, (left, right) in enumerate(zip(trace.events, pair.events))
                    if left != right
                )
                if trace.first_invalid_step != difference_step:
                    errors.append(f"pair difference does not match first error for {trace.trace_id}")
        return errors

    def manual_sample(self, per_label: int, seed: int) -> list[Trace]:
        valid = [trace for trace in self.traces if trace.is_valid]
        invalid = [trace for trace in self.traces if not trace.is_valid]
        if len(valid) < per_label or len(invalid) < per_label:
            raise ValueError("not enough traces for the requested balanced sample")
        rng = random.Random(seed)
        sample = rng.sample(valid, per_label) + rng.sample(invalid, per_label)
        rng.shuffle(sample)
        return sample

    @staticmethod
    def _length_summary(traces: list[Trace]) -> dict[str, float | int]:
        lengths = [len(trace.events) for trace in traces]
        if not lengths:
            return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0, "max": 0}
        return {
            "count": len(lengths),
            "mean": round(mean(lengths), 6),
            "median": median(lengths),
            "min": min(lengths),
            "max": max(lengths),
        }
