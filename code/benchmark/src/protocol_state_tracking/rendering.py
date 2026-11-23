from __future__ import annotations

import json
import random
from typing import Any, Literal

from protocol_state_tracking.models import Protocol, Trace

Supervision = Literal["final_answer", "full_snapshot", "compact_delta", "shuffled_delta"]


def render_protocol(protocol: Protocol) -> str:
    transitions = "\n".join(
        f"  {item.source} + {item.event} -> {item.target}"
        for item in protocol.transitions
    )
    return "\n".join([
        f"protocol_id: {protocol.protocol_id}",
        f"states: {', '.join(protocol.states)}",
        f"initial_state: {protocol.initial_state}",
        f"terminal_states: {', '.join(protocol.terminal_states)}",
        f"events: {', '.join(protocol.events)}",
        "transitions:",
        transitions,
    ])


def render_input(protocol: Protocol, trace: Trace) -> str:
    events = "\n".join(f"  {i}. {event}" for i, event in enumerate(trace.events, 1))
    return ("PROTOCOL:\n" + render_protocol(protocol) + "\n\nTRACE:\n"
            f"initial_state: {trace.initial_state}\nevents:\n{events}\n\n"
            "TASK:\nDetermine the protocol state trajectory and validity. "
            "Return only the requested JSON object.")


def render_target(trace: Trace, supervision: Supervision) -> dict[str, Any]:
    base: dict[str, Any] = {"is_valid": trace.is_valid}
    if supervision == "final_answer":
        return base
    if supervision == "full_snapshot":
        base["states"] = trace.states
        base["first_invalid_step"] = trace.first_invalid_step
        return base
    changes = [
        {"step": step.step, "from": step.state_before, "to": step.state_after}
        for step in trace.steps if step.is_valid and step.state_after is not None
    ]
    if supervision == "shuffled_delta":
        random.Random(trace.trace_id).shuffle(changes)
    base["state_changes"] = changes
    base["first_invalid_step"] = trace.first_invalid_step
    return base


def render_example(protocol: Protocol, trace: Trace, supervision: Supervision, split: str) -> dict[str, Any]:
    input_text = render_input(protocol, trace)
    target_text = json.dumps(render_target(trace, supervision), separators=(",", ":"), ensure_ascii=False)
    return {"example_id": f"{trace.trace_id}__{supervision}", "trace_id": trace.trace_id,
            "protocol_id": trace.protocol_id, "split": split, "supervision": supervision,
            "input": input_text, "target": target_text,
            "input_tokens": len(input_text.split()), "target_tokens": len(target_text.split())}
