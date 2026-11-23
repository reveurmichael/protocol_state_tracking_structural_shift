"""Generate a fresh, structurally nested branch/merge confirmation set.

The generated graph has an outer two-way branch. One side contains a nested
three-way branch whose paths merge before a final outer merge. This script is
CPU-only and refuses to overwrite outputs or reuse a topology found under the
comparison root (topology matching ignores state/event names).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from protocol_state_tracking.interpreter import ProtocolInterpreter
from protocol_state_tracking.models import Protocol, Trace, Transition
from protocol_state_tracking.rendering import render_input


def make_protocol(index: int, seed: int) -> Protocol:
    tag = f"N{index:03d}"
    states = [f"{tag}_S{i}" for i in range(8)]
    names = [
        "OUTER_DEEP", "OUTER_SHORT", "INNER_A", "INNER_B", "INNER_C",
        "JOIN_A", "JOIN_B", "JOIN_C", "OUTER_JOIN_DEEP", "OUTER_JOIN_SHORT",
    ]
    events = [f"{tag}_{name}" for name in names]
    transitions = [
        Transition(source=states[0], event=events[0], target=states[1]),
        Transition(source=states[0], event=events[1], target=states[2]),
        Transition(source=states[1], event=events[2], target=states[3]),
        Transition(source=states[1], event=events[3], target=states[4]),
        Transition(source=states[1], event=events[4], target=states[5]),
        Transition(source=states[3], event=events[5], target=states[6]),
        Transition(source=states[4], event=events[6], target=states[6]),
        Transition(source=states[5], event=events[7], target=states[6]),
        Transition(source=states[6], event=events[8], target=states[7]),
        Transition(source=states[2], event=events[9], target=states[7]),
    ]
    return Protocol(
        protocol_id=f"nested_confirm_{index:03d}",
        family_id="nested_branch_merge",
        states=states,
        initial_state=states[0],
        terminal_states=[states[7]],
        events=events,
        transitions=transitions,
        motifs=["outer_branch", "nested_three_way_branch", "nested_merge", "outer_merge"],
        generator_seed=seed + index,
    )


def routes(protocol: Protocol) -> list[list[str]]:
    e = protocol.events
    return [
        [e[0], e[2], e[5], e[8]],
        [e[0], e[3], e[6], e[8]],
        [e[0], e[4], e[7], e[8]],
        [e[1], e[9]],
    ]


def graph(protocol: dict[str, Any]) -> dict[str, Any]:
    g: dict[str, Any] = {"nodes": {}, "edges": Counter()}
    initial = protocol["initial_state"]
    terminals = set(protocol["terminal_states"])
    for state in protocol["states"]:
        g["nodes"][state] = {"initial": state == initial, "terminal": state in terminals}
    for transition in protocol["transitions"]:
        g["edges"][(transition["source"], transition["target"])] += 1
    return g


def is_same_topology(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if len(left["nodes"]) != len(right["nodes"]):
        return False
    def degree(value: dict[str, Any], node: str) -> tuple[int, int]:
        return (sum(count for (_, target), count in value["edges"].items() if target == node),
                sum(count for (source, _), count in value["edges"].items() if source == node))
    left_nodes = sorted(left["nodes"], key=lambda node: (
        left["nodes"][node]["initial"], left["nodes"][node]["terminal"], degree(left, node)))
    candidates = {node: [other for other in right["nodes"]
                         if left["nodes"][node] == right["nodes"][other]
                         and degree(left, node) == degree(right, other)]
                  for node in left_nodes}
    if any(not values for values in candidates.values()):
        return False
    mapping: dict[str, str] = {}
    used: set[str] = set()
    def search(position: int) -> bool:
        if position == len(left_nodes):
            return True
        node = left_nodes[position]
        for other in candidates[node]:
            if other in used:
                continue
            if any((left["edges"][(node, mapped_node)]
                    != right["edges"][(other, mapped_other)])
                   or (left["edges"][(mapped_node, node)]
                       != right["edges"][(mapped_other, other)])
                   for mapped_node, mapped_other in mapping.items()):
                continue
            mapping[node] = other
            used.add(other)
            if search(position + 1):
                return True
            used.remove(other)
            del mapping[node]
        return False
    return search(0)


def is_connected(value: dict[str, Any]) -> bool:
    nodes = set(value["nodes"])
    if not nodes:
        return False
    seen = {next(iter(nodes))}
    while True:
        expanded = (seen | {b for (a, b), count in value["edges"].items() if count and a in seen}
                    | {a for (a, b), count in value["edges"].items() if count and b in seen})
        if expanded == seen:
            return len(seen) == len(nodes)
        seen = expanded


def extract_protocol(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if "protocol" in value and isinstance(value["protocol"], dict):
        value = value["protocol"]
    if (isinstance(value.get("states"), list)
            and isinstance(value.get("transitions"), list)
            and isinstance(value.get("initial_state"), str)
            and isinstance(value.get("terminal_states"), list)):
        return value
    return None


def scan_prior_protocols(root: Path) -> tuple[list[tuple[Path, str, dict[str, Any]]], list[str]]:
    found: list[tuple[Path, str, dict[str, Any]]] = []
    unreadable: list[str] = []
    files = sorted(root.rglob("*.jsonl")) if root.exists() else []
    for path in files:
        try:
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = extract_protocol(json.loads(line))
                if row is not None:
                    found.append((path, f"line {line_number}", graph(row)))
        except (OSError, json.JSONDecodeError) as exc:
            unreadable.append(f"{path}: {exc}")
    return found, unreadable


def replay_events(protocol: Protocol, events: list[str], trace_id: str,
                  seed: int, paired_trace_id: str) -> Trace:
    return ProtocolInterpreter(protocol).execute(
        events, trace_id=trace_id, generator_seed=seed,
        paired_trace_id=paired_trace_id, target_length=len(events),
    )


def make_invalid_events(protocol: Protocol, valid_events: list[str], position: int,
                        rng: random.Random) -> list[str]:
    interpreter = ProtocolInterpreter(protocol)
    state = protocol.initial_state
    for event in valid_events[:position - 1]:
        transition = next(t for t in protocol.transitions
                          if t.source == state and t.event == event)
        state = transition.target
    legal = set(interpreter.legal_actions(state))
    illegal_declared = sorted(set(protocol.events) - legal)
    if not illegal_declared:
        raise ValueError(f"No declared illegal event at {state}")
    result = valid_events.copy()
    result[position - 1] = rng.choice(illegal_declared)
    return result


def build_rows(protocols: list[Protocol], seed: int) -> tuple[list[Trace], list[dict[str, Any]], list[dict[str, Any]]]:
    traces: list[Trace] = []
    runners: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    for protocol_index, protocol in enumerate(protocols):
        for route_index, valid_events in enumerate(routes(protocol)):
            # Two valid paths from the nested side and the outer short path are
            # all represented. Exactly half of pairs fail at step 1 overall.
            first_invalid = (route_index + protocol_index) % 4 in (0, 1)
            invalid_position = 1 if first_invalid else (
                2 if len(valid_events) == 2 else 2 + ((route_index + protocol_index) % 3)
            )
            pair_id = f"{protocol.protocol_id}_path_{route_index + 1:02d}"
            valid_id, invalid_id = f"{pair_id}_valid", f"{pair_id}_invalid"
            invalid_events = make_invalid_events(
                protocol, valid_events, invalid_position,
                random.Random(seed + protocol_index * 101 + route_index),
            )
            pair = [
                replay_events(protocol, valid_events, valid_id,
                              seed + protocol_index * 1000 + route_index, invalid_id),
                replay_events(protocol, invalid_events, invalid_id,
                              seed + protocol_index * 1000 + route_index, valid_id),
            ]
            for trace in pair:
                if trace.is_valid != trace_id_is_valid(trace.trace_id):
                    raise ValueError(f"Trace suffix/label mismatch: {trace.trace_id}")
                stratum = ("valid" if trace.is_valid else
                           "first_invalid" if trace.first_invalid_step == 1 else "later_invalid")
                traces.append(trace)
                runners.append({
                    "trace_id": trace.trace_id,
                    "protocol_id": protocol.protocol_id,
                    "stratum": stratum,
                    "input": render_input(protocol, trace),
                })
                changes = [
                    {"step": step.step, "from": step.state_before, "to": step.state_after}
                    for step in trace.steps if step.is_valid and step.state_after is not None
                ]
                gold.append({
                    "trace_id": trace.trace_id,
                    "protocol_id": protocol.protocol_id,
                    "stratum": stratum,
                    "label": {"is_valid": trace.is_valid,
                              "state_changes": changes,
                              "first_invalid_step": trace.first_invalid_step},
                })
    return traces, runners, gold


def verify(protocols: list[Protocol], traces: list[Trace]) -> dict[str, Any]:
    expected_trace_count = len(protocols) * 8
    if len(traces) != expected_trace_count:
        raise ValueError(f"Expected {expected_trace_count} traces, got {len(traces)}")
    if len({t.trace_id for t in traces}) != len(traces):
        raise ValueError("Duplicate trace IDs")
    counts = Counter("valid" if t.is_valid else
                     "first_invalid" if t.first_invalid_step == 1 else "later_invalid"
                     for t in traces)
    if counts["valid"] != expected_trace_count // 2:
        raise ValueError(f"Unexpected valid/invalid balance: {counts}")
    pair_map: dict[str, list[Trace]] = defaultdict(list)
    by_id = {t.trace_id: t for t in traces}
    for trace in traces:
        if trace.paired_trace_id not in by_id:
            raise ValueError(f"Missing pair partner for {trace.trace_id}")
        if by_id[trace.paired_trace_id].paired_trace_id != trace.trace_id:
            raise ValueError(f"Non-reciprocal pair for {trace.trace_id}")
        pair_map[trace.trace_id.rsplit("_", 1)[0]].append(trace)
        replayed = ProtocolInterpreter(protocols[int(trace.protocol_id.rsplit("_", 1)[1]) - 1]).execute(
            trace.events, trace_id=trace.trace_id, generator_seed=trace.generator_seed,
            paired_trace_id=trace.paired_trace_id, target_length=trace.target_length,
        )
        if replayed.model_dump(exclude={"generator_seed"}) != trace.model_dump(exclude={"generator_seed"}):
            raise ValueError(f"Replay mismatch for {trace.trace_id}")
    if len(pair_map) != len(protocols) * 4 or any(len(rows) != 2 for rows in pair_map.values()):
        raise ValueError("Pair count/member mismatch")
    for pair_id, rows in pair_map.items():
        valid = next((t for t in rows if t.is_valid), None)
        invalid = next((t for t in rows if not t.is_valid), None)
        if valid is None or invalid is None or len(valid.events) != len(invalid.events):
            raise ValueError(f"Malformed pair {pair_id}")
        changed = [i for i, (a, b) in enumerate(zip(valid.events, invalid.events), 1) if a != b]
        if changed != [invalid.first_invalid_step]:
            raise ValueError(f"Pair does not differ only at its invalid event: {pair_id}")
    return {"protocol_count": len(protocols), "pair_count": len(pair_map),
            "trace_count": len(traces), "strata": dict(sorted(counts.items()))}


def trace_id_is_valid(trace_id: str) -> bool:
    return trace_id.endswith("_valid") and not trace_id.endswith("_invalid")


def write_jsonl(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            value = row.model_dump(mode="json") if hasattr(row, "model_dump") else row
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument("--protocols", type=int, default=64,
                        help="must be divisible by 4; default yields 512 traces")
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--dry-run", action="store_true",
                        help="generate and audit in memory without writing files")
    parser.add_argument("--prior-protocols", type=Path, action="append", default=[],
                        help="additional prior protocols.jsonl file to include in novelty scan")
    args = parser.parse_args()
    if args.protocols <= 0 or args.protocols % 4:
        parser.error("--protocols must be a positive multiple of 4")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")

    protocols = [make_protocol(i + 1, args.seed) for i in range(args.protocols)]
    if any(not is_connected(graph(p.model_dump())) for p in protocols):
        raise ValueError("Generated protocol contains unreachable/disconnected states")
    prior, unreadable = scan_prior_protocols(args.compare_root.resolve())
    for prior_path in args.prior_protocols:
        try:
            for line_number, line in enumerate(prior_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = extract_protocol(json.loads(line))
                if row is not None:
                    prior.append((prior_path.resolve(), f"line {line_number}", graph(row)))
        except (OSError, json.JSONDecodeError) as exc:
            unreadable.append(f"{prior_path}: {exc}")
    if unreadable:
        raise RuntimeError("Could not fully scan comparison root:\n" + "\n".join(unreadable))
    new_graph = graph(protocols[0].model_dump())
    overlaps = [(str(path), location) for path, location, old_graph in prior
                if is_same_topology(new_graph, old_graph)]
    if overlaps:
        raise ValueError("Nested topology is isomorphic to prior protocols: " + repr(overlaps[:10]))

    traces, runners, gold = build_rows(protocols, args.seed)
    audit = verify(protocols, traces)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "output_dir": str(output_dir), **audit,
                          "prior_protocol_count": len(prior),
                          "isomorphic_prior_protocols": 0}, indent=2, ensure_ascii=False))
        return
    output_dir.mkdir(parents=True)
    write_jsonl(output_dir / "raw" / "protocols.jsonl", protocols)
    write_jsonl(output_dir / "raw" / "traces.jsonl", traces)
    write_jsonl(output_dir / "eval" / "runner.jsonl", runners)
    write_jsonl(output_dir / "eval" / "gold.jsonl", gold)
    data_files = [output_dir / "raw" / "protocols.jsonl",
                  output_dir / "raw" / "traces.jsonl",
                  output_dir / "eval" / "runner.jsonl",
                  output_dir / "eval" / "gold.jsonl"]
    manifest = {
        "dataset_id": output_dir.name,
        "generator": Path(__file__).name,
        "seed": args.seed,
        "protocol_count": len(protocols),
        "pair_count": len(traces) // 2,
        "trace_count": len(traces),
        "topology": "outer 2-way branch; nested 3-way branch and merge; outer merge",
        "structural_isomorphism_scan": {
            "comparison_root": str(args.compare_root.resolve()),
            "prior_protocol_rows_scanned": len(prior),
            "prior_jsonl_files_scanned": len(list(args.compare_root.resolve().rglob("*.jsonl")))
            if args.compare_root.exists() else 0,
            "additional_protocol_files": [str(path.resolve()) for path in args.prior_protocols],
            "isomorphic_prior_protocols": 0,
        },
        "files": {path.relative_to(output_dir).as_posix(): {
            "sha256": sha256(path), "bytes": path.stat().st_size,
            "lines": sum(1 for _ in path.open("r", encoding="utf-8")),
        } for path in data_files},
        "audit": audit,
        "note": "Fresh generated structural-OOD candidate; scan scope is recorded and must be checked before claiming global novelty.",
    }
    (output_dir / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
