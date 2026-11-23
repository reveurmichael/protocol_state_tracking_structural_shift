"""Build 24 controlled protocol quartets (96 inputs), without model inference.

Server: python A5_E1_build_pilot.py
Optional --e0-report binds the pilot manifest to a supplied E0.3 v2 report.
Original datasets/results are read-only. New files go to a unique e1_pilot_*.
Only PASS_ALL_CHECKS publishes pilot.jsonl. --skip-tokenizer is for local
preview only and produces pilot_draft.jsonl, never a ready-to-evaluate dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import traceback

POSITIONS = (2, 4, 8)
PER_POSITION = 8
SEED = 20261108


def stable(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_obj(obj):
    return hashlib.sha256(stable(obj).encode("utf-8")).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def reference_execute(protocol, events):
    lookup = {}
    for t in protocol["transitions"]:
        key = (t["source"], t["event"])
        if key in lookup:
            raise ValueError("Nondeterministic/duplicate transition")
        lookup[key] = t["target"]
    state = protocol["initial_state"]
    changes = []
    for step, event in enumerate(events, 1):
        key = (state, event)
        if key not in lookup:
            return {"is_valid": False, "state_changes": changes, "first_invalid_step": step}
        nxt = lookup[key]
        changes.append({"step": step, "from": state, "to": nxt})
        state = nxt
    return {"is_valid": True, "state_changes": changes, "first_invalid_step": None}


def structure_fingerprint(protocol, rounds=6):
    """Rename-invariant directed relational graph refinement, not full canonization.

    States, events and transition instances become distinct node types. Edge
    roles distinguish source/event/target. Initial/terminal state markers are
    preserved, literal names and rule order are discarded. Unequal invariants
    rule out a pure rename-isomorphism; equal invariants are rejected
    conservatively. This does not test independence from historical training.
    """
    nodes, adjacency = {}, defaultdict(list)
    for s in protocol["states"]:
        node = ("s", s)
        nodes[node] = hash_obj(["state", s == protocol["initial_state"], s in protocol["terminal_states"]])
    for e in protocol["events"]:
        nodes[("e", e)] = hash_obj(["event"])
    for index, t in enumerate(protocol["transitions"]):
        node = ("t", index)
        nodes[node] = hash_obj(["transition"])
        for role, other in (("source", ("s", t["source"])),
                            ("target", ("s", t["target"])), ("event", ("e", t["event"]))):
            adjacency[node].append(("out_" + role, other))
            adjacency[other].append(("in_" + role, node))
    colors = nodes
    for _ in range(rounds):
        colors = {node: hash_obj([color, sorted((role, colors[other]) for role, other in adjacency[node])])
                  for node, color in colors.items()}
    return hash_obj(sorted(colors.values()))


def render_independent(protocol, events):
    rule_lines = "\n".join(f"  {t['source']} + {t['event']} -> {t['target']}" for t in protocol["transitions"])
    protocol_text = "\n".join([
        f"protocol_id: {protocol['protocol_id']}",
        "states: " + ", ".join(protocol["states"]),
        "initial_state: " + protocol["initial_state"],
        "terminal_states: " + ", ".join(protocol["terminal_states"]),
        "events: " + ", ".join(protocol["events"]), "transitions:", rule_lines])
    trace = "\n".join(f"  {i}. {e}" for i, e in enumerate(events, 1))
    return ("PROTOCOL:\n" + protocol_text + "\n\nTRACE:\ninitial_state: " + protocol["initial_state"]
            + "\nevents:\n" + trace + "\n\nTASK:\nDetermine the protocol state trajectory and validity. "
            "Return only the requested JSON object.")


def make_group(rng, group_index, step, variant_index):
    gid = f"a5_pilot_{group_index:04d}"
    # The first event selects a branch. All subsequent history events are shared.
    start, left, right, goal = 0, 1, 2, 3
    states = [0, 1, 2, 3]
    rules = [(start, "branch_a", left), (start, "branch_b", right)]
    mid_events = [f"mid_{t}" for t in range(step - 2)]
    for event in mid_events:
        nxt = []
        for previous in (left, right):
            if rng.random() < 0.35:
                after = previous
            else:
                after = len(states)
                states.append(after)
            rules.append((previous, event, after))
            nxt.append(after)
        left, right = nxt
    terminal_end = variant_index % 2 == 0
    if terminal_end:
        destination = goal
    else:
        destination = len(states)
        states.append(destination)
        rules.append((destination, "finish", goal))
    specials = [(left, "query_x", destination), (right, "query_z", destination)]
    rules.extend(specials)
    # Vary connected distractor graph structure, not just textual names.
    # Distractor events never appear in the tested histories or final query.
    noise_events = [f"noise_{j}" for j in range(rng.randint(2, 4))]
    occupied = {(s, e) for s, e, _ in rules}
    for _ in range(rng.randint(1, 3)):
        source = rng.choice([s for s in states if s != goal])
        available = [e for e in noise_events if (source, e) not in occupied]
        if not available:
            continue
        event = rng.choice(available)
        new = len(states)
        states.append(new)
        rules.append((source, event, new)); occupied.add((source, event))
        event2 = rng.choice(noise_events)
        rules.append((new, event2, rng.choice(states))); occupied.add((new, event2))
    for _ in range(rng.randint(2, 5)):
        options = [(s, e) for s in states if s != goal for e in noise_events if (s, e) not in occupied]
        if not options:
            break
        source, event = rng.choice(options)
        rules.append((source, event, rng.choice(states))); occupied.add((source, event))
    events = sorted({e for _, e, _ in rules})
    state_pool = [f"S{i:02d}" for i in range(len(states))]
    event_pool = [f"EV{i:02d}" for i in range(len(events))]
    rng.shuffle(state_pool); rng.shuffle(event_pool)
    smap = dict(zip(states, state_pool))
    emap = dict(zip(events, event_pool))
    # Both rule variants use exactly the same rule-line order. Across each
    # length stratum, the relevant x-rule precedes/follows its counterpart 4/4.
    rng.shuffle(rules)
    a_index = rules.index(specials[0]); b_index = rules.index(specials[1])
    desired_a_first = (variant_index // 2) % 2 == 0
    if (a_index < b_index) != desired_a_first:
        rules[a_index], rules[b_index] = rules[b_index], rules[a_index]
    shown_states = [smap[s] for s in states]; rng.shuffle(shown_states)
    shown_events = [emap[e] for e in events]; rng.shuffle(shown_events)
    protocols = {}
    for rule_condition in ("A", "B"):
        rendered_rules = []
        for source, event, target in rules:
            if rule_condition == "B":
                if source == left and event == "query_x":
                    event = "query_z"
                elif source == right and event == "query_z":
                    event = "query_x"
            rendered_rules.append({"source": smap[source], "event": emap[event], "target": smap[target]})
        protocols[rule_condition] = {
            "protocol_id": gid,  # Same visible ID in both rule conditions: no A/B label leak.
            "family_id": gid + "_structure_group", "states": shown_states,
            "initial_state": smap[start], "terminal_states": [smap[goal]],
            "events": shown_events, "transitions": rendered_rules,
            "motifs": ["controlled_rule_history_quartet"], "generator_seed": SEED,
        }
    histories = {"h0": [emap["branch_a"]] + [emap[e] for e in mid_events],
                 "h1": [emap["branch_b"]] + [emap[e] for e in mid_events]}
    return {"quartet_id": gid, "canonical_family_id": gid + "_structure_group",
            "critical_step": step, "valid_end_is_terminal": terminal_end,
            "histories": histories, "query_event": emap["query_x"],
            "reference_states_before_query": {"h0": smap[left], "h1": smap[right]},
            "protocols": protocols,
            "structure_fingerprints": {r: structure_fingerprint(p) for r, p in protocols.items()},
            "metadata_not_shown_to_model": ["rule_condition", "history_condition", "label", "critical_step"]}


def verify_group(group):
    p_a, p_b = group["protocols"]["A"], group["protocols"]["B"]
    if len(p_a["transitions"]) != len(p_b["transitions"]):
        raise AssertionError("Rule count changed")
    changed = [(a, b) for a, b in zip(p_a["transitions"], p_b["transitions"]) if a != b]
    if len(changed) != 2 or any(a["source"] != b["source"] or a["target"] != b["target"] for a, b in changed):
        raise AssertionError("Rule control changes more than the two event bindings")
    histories = group["histories"]
    if histories["h0"][0] == histories["h1"][0] or histories["h0"][1:] != histories["h1"][1:]:
        raise AssertionError("Histories must differ only at the first event")
    labels = {}
    for rule in ("A", "B"):
        for history in ("h0", "h1"):
            events = histories[history] + [group["query_event"]]
            label = reference_execute(group["protocols"][rule], events)
            expected = (rule == "A") == (history == "h0")
            if len(events) != group["critical_step"] or label["is_valid"] is not expected:
                raise AssertionError("Four-cell truth table mismatch")
            if not expected and label["first_invalid_step"] != len(events):
                raise AssertionError("Unexpected invalid prefix")
            prefix = reference_execute(group["protocols"][rule], histories[history])
            if not prefix["is_valid"] or prefix["state_changes"][-1]["to"] != group["reference_states_before_query"][history]:
                raise AssertionError("History does not reach expected distinct state")
            labels[(rule, history)] = label
    if labels[("A", "h0")]["state_changes"][:-1] != labels[("B", "h0")]["state_changes"]:
        raise AssertionError("Rule swap unexpectedly changes h0 legal prefix")
    if labels[("B", "h1")]["state_changes"][:-1] != labels[("A", "h1")]["state_changes"]:
        raise AssertionError("Rule swap unexpectedly changes h1 legal prefix")
    return labels


def build_groups(seed):
    rng = random.Random(seed)
    groups, seen, rejected = [], set(), 0
    for step in POSITIONS:
        for variant in range(PER_POSITION):
            for attempt in range(500):
                group = make_group(rng, len(groups) + 1, step, variant)
                for protocol in group["protocols"].values():
                    protocol["generator_seed"] = seed
                verify_group(group)
                fingerprints = set(group["structure_fingerprints"].values())
                if fingerprints & seen:
                    rejected += 1
                    continue
                groups.append(group); seen.update(fingerprints)
                break
            else:
                raise RuntimeError("Could not generate enough distinct structure-invariant groups")
    return groups, rejected


def get_system_message(path):
    systems = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            if len(msgs) != 3 or [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                raise ValueError("Training dataset is not consistently system/user/assistant; inspect template")
            systems.add(msgs[0]["content"])
    if len(systems) != 1:
        raise ValueError("Expected exactly one training system-message template")
    return next(iter(systems))


def project_crosscheck(groups, system):
    from protocol_state_tracking.models import Protocol
    from protocol_state_tracking.interpreter import ProtocolInterpreter
    from protocol_state_tracking.rendering import render_input, render_target
    rows = []
    for group in groups:
        expected = verify_group(group)
        for rule in ("A", "B"):
            protocol = Protocol(**group["protocols"][rule])
            for history in ("h0", "h1"):
                events = group["histories"][history] + [group["query_event"]]
                tid = f"{group['quartet_id']}_{rule}_{history}"
                trace = ProtocolInterpreter(protocol).execute(events=events, trace_id=tid, generator_seed=protocol.generator_seed)
                label = render_target(trace, "compact_delta")
                if label != expected[(rule, history)]:
                    raise AssertionError(f"Project interpreter disagrees with independent replay: {tid}")
                text = render_input(protocol, trace)
                if text != render_independent(group["protocols"][rule], events):
                    raise AssertionError(f"Project input renderer differs from independently audited form: {tid}")
                rows.append({"id": tid + "__compact_delta", "trace_id": tid,
                             "protocol_id": group["quartet_id"], "quartet_id": group["quartet_id"],
                             "pair_id": f"{group['quartet_id']}_{rule}",
                             "canonical_family_id": group["canonical_family_id"],
                             "split": "mechanistic_pilot", "rule_condition": rule,
                             "history_condition": history, "critical_step": group["critical_step"],
                             "protocol": group["protocols"][rule], "trace_events": events,
                             "label": label, "messages": [
                                 {"role": "system", "content": system},
                                 {"role": "user", "content": text},
                                 {"role": "assistant", "content": json.dumps(label, ensure_ascii=False, separators=(",", ":"))}],
                             "metadata_policy": "Only messages[:-1] may be passed as the model prompt; no other columns."})
    random.Random(groups[0]["protocols"]["A"]["generator_seed"] + 1).shuffle(rows)
    return rows


def audit_rows(rows):
    if len(rows) != 96 or len({r["trace_id"] for r in rows}) != 96:
        raise AssertionError("Expected exactly 96 uniquely identified inputs")
    if len({r["messages"][1]["content"] for r in rows}) != 96:
        raise AssertionError("Duplicate rendered user prompts")
    pairs, quartets = defaultdict(list), defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
        quartets[row["quartet_id"]].append(row)
        if json.loads(row["messages"][-1]["content"]) != row["label"]:
            raise AssertionError("Assistant target disagrees with label")
    if len(pairs) != 48 or len(quartets) != 24:
        raise AssertionError("Incorrect pair/quartet count")
    for pid, group in pairs.items():
        if len(group) != 2 or {r["label"]["is_valid"] for r in group} != {True, False}:
            raise AssertionError("Pair is not one legal + one illegal example: " + pid)
        if len({r["rule_condition"] for r in group}) != 1:
            raise AssertionError("Pair mixes rule conditions")
    for gid, group in quartets.items():
        if {(r["rule_condition"], r["history_condition"]) for r in group} != {("A", "h0"), ("A", "h1"), ("B", "h0"), ("B", "h1")}:
            raise AssertionError("Missing/duplicate four-cell condition: " + gid)
        if len({r["trace_events"][-1] for r in group}) != 1 or len({len(r["trace_events"]) for r in group}) != 1:
            raise AssertionError("Final event/position not controlled within quartet")
    return {"status": "PASS", "unique_prompts": 96, "validated_pairs": 48, "validated_quartets": 24}


def tokenize_checks(rows, model, max_length, max_new):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    if tokenizer.eos_token is None:
        raise ValueError("Tokenizer EOS token missing")
    details, failures = [], []
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = encode(prompt)
        prefix = prompt + '{"is_valid":'
        prefix_ids = encode(prefix)
        faults = []
        if tokenizer(prompt)["input_ids"] != ids:
            faults.append("default_special_tokens_differ")
        direct = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False)
        if hasattr(direct, "keys"):
            direct = direct["input_ids"]
        if list(direct) != ids:
            faults.append("direct_template_tokens_differ")
        candidate_tokens = {}
        for candidate in ("true,", "false,"):
            joined = encode(prefix + candidate)
            if joined[:len(prefix_ids)] != prefix_ids or len(joined) <= len(prefix_ids):
                faults.append("candidate_boundary_mismatch:" + candidate)
            candidate_tokens[candidate] = joined[len(prefix_ids):]
            if len(joined) > max_length:
                faults.append("diagnostic_over_input_budget")
        answer_len = len(encode(row["messages"][-1]["content"] + tokenizer.eos_token))
        if len(ids) > max_length:
            faults.append("native_prompt_over_budget")
        if answer_len > max_new:
            faults.append("reference_answer_over_generation_budget")
        entry = {"trace_id": row["trace_id"], "quartet_id": row["quartet_id"],
                 "prompt_tokens": len(ids), "diagnostic_prefix_tokens": len(prefix_ids),
                 "reference_answer_tokens": answer_len, "candidate_suffix_ids": candidate_tokens,
                 "failures": faults}
        details.append(entry)
        if faults:
            failures.append({"trace_id": row["trace_id"], "failures": faults})
    grouped = defaultdict(list)
    for detail in details:
        grouped[detail["quartet_id"]].append(detail)
    for gid, group in grouped.items():
        if len({x["prompt_tokens"] for x in group}) != 1 or len({x["diagnostic_prefix_tokens"] for x in group}) != 1:
            failures.append({"quartet_id": gid, "failures": ["within_quartet_token_lengths_differ"]})
    return {"status": "PASS" if not failures else "NEEDS_REVIEW", "failures": failures,
            "max_prompt_tokens": max(x["prompt_tokens"] for x in details),
            "max_reference_answer_tokens": max(x["reference_answer_tokens"] for x in details),
            "equal_prompt_length_quartets": sum(len({x["prompt_tokens"] for x in g}) == 1 for g in grouped.values()),
            "tokenizer_class": type(tokenizer).__name__, "details": details}


def self_test():
    groups, rejected = build_groups(SEED)
    again, _ = build_groups(SEED)
    assert stable(groups) == stable(again), "Generator must be deterministic"
    assert len(groups) == 24
    cells = 0
    fingerprints = set()
    for group in groups:
        labels = verify_group(group)
        assert len(labels) == 4 and sum(x["is_valid"] for x in labels.values()) == 2
        cells += 4
        these = set(group["structure_fingerprints"].values())
        assert not these & fingerprints
        fingerprints.update(these)
    protocol = deepcopy(groups[0]["protocols"]["A"])
    smap = {s: f"RENAMED_STATE_{i}" for i, s in enumerate(protocol["states"])}
    emap = {e: f"RENAMED_EVENT_{i}" for i, e in enumerate(protocol["events"])}
    renamed = deepcopy(protocol)
    renamed["states"] = list(reversed([smap[s] for s in protocol["states"]]))
    renamed["events"] = list(reversed([emap[e] for e in protocol["events"]]))
    renamed["initial_state"] = smap[protocol["initial_state"]]
    renamed["terminal_states"] = [smap[s] for s in protocol["terminal_states"]]
    renamed["transitions"] = list(reversed([{"source": smap[t["source"]], "event": emap[t["event"]],
                                             "target": smap[t["target"]]} for t in protocol["transitions"]]))
    assert structure_fingerprint(protocol) == structure_fingerprint(renamed), "Structure check leaked names/order"
    corrupted = deepcopy(groups[0])
    corrupted["protocols"]["B"] = deepcopy(corrupted["protocols"]["A"])
    try:
        verify_group(corrupted)
    except AssertionError:
        pass
    else:
        raise AssertionError("Missing rule swap was not detected")
    return {"status": "PASS", "quartets": 24, "cells": cells,
            "checks": ["deterministic_generation", "all_24_truth_tables", "distinct_history_states",
                       "common_history_suffixes", "rule_changes_limited_to_two_bindings",
                       "no_cross_group_structure_invariant_duplicates", "rename_and_rule_order_invariance",
                       "broken_rule_control_rejected"], "conservative_duplicate_rejections": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/models/Qwen3-8B"))
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--e0-report", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--skip-tokenizer", action="store_true", help="Preview only; does not publish pilot.jsonl")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    tests = self_test()
    print(f"Generator self-tests: PASS ({len(tests['checks'])} categories; 24 quartets / 96 cells)", flush=True)
    if args.self_test:
        return
    if not args.root.is_dir():
        raise FileNotFoundError("Project directory not found: " + str(args.root))
    sys.path.insert(0, str(args.root / "src"))
    parent = args.output_parent or args.root / "outputs/a5_mechanistic"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="e1_pilot_", dir=str(parent)))
    print("Output directory:", out, flush=True)
    manifest = {"stage": "E1_pilot_data", "generator_seed": args.seed, "script_sha256": sha256(__file__),
                "self_tests": tests, "status": "INCOMPLETE", "e0_binding": "NOT_SUPPLIED",
                "input_budget": args.max_length, "generation_budget": args.max_new_tokens,
                "model_inference_performed": False,
                "scope": ["Pilot only, not discovery or confirmation", "No model-based selection of inputs",
                          "Structure screen only within this pilot; independence from historical train/test structures not certified",
                          "All derived versions stay in pilot, never become confirmation data",
                          "Three position strata also vary graph/history structure: not a pure causal effect of length",
                          "No abstract, results table, or historical dataset is modified"],
                "structure_screen": "Six-round name/order-invariant relational graph refinement. Equal invariants rejected conservatively; not full graph canonization.",
                "data_generation": "Two distinct history branches, common suffix, two swapped rule bindings, random naming and connected distractors",
                "prompt_policy": "Identical system template from training; only messages[:-1] supplied to models; metadata and reference never included."}
    rows = []
    try:
        if args.e0_report:
            e0 = json.loads(args.e0_report.read_text(encoding="utf-8"))
            if e0.get("overall_status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
                raise ValueError("Supplied E0 report did not pass its engineering scope")
            manifest["e0_binding"] = {"path": str(args.e0_report), "sha256": sha256(args.e0_report),
                                      "scope": e0.get("scope_limits"), "tokenizer_and_config_files_match": {}}
            old_model = e0.get("configuration", {}).get("model")
            if old_model and Path(old_model).resolve() != args.model.resolve():
                raise ValueError("Tokenizer model path differs from E0")
            for name, old_hash in e0.get("tokenizer_files", {}).items():
                path = args.model / name
                match = path.is_file() and sha256(path) == old_hash
                manifest["e0_binding"]["tokenizer_and_config_files_match"][name] = match
                if not match:
                    raise ValueError("Tokenizer/config changed after E0: " + name)
        train = args.root / "datasets/protocol_state_tracking_v1/chat/compact_delta/train.jsonl"
        system = get_system_message(train)
        manifest["system_template"] = system
        manifest["system_template_source_sha256"] = sha256(train)
        groups, rejected = build_groups(args.seed)
        print("Checking independent labels against project interpreter ...", flush=True)
        rows = project_crosscheck(groups, system)
        manifest["pair_and_quartet_audit"] = audit_rows(rows)
        manifest["reference_crosscheck"] = {"status": "PASS", "passed": len(rows), "total": 96}
        manifest["code_hashes"] = {name: sha256(args.root / "src/protocol_state_tracking" / name)
                                   for name in ("models.py", "interpreter.py", "rendering.py")}
        manifest["quartets"] = len(groups)
        manifest["rows"] = len(rows)
        manifest["valid"] = sum(r["label"]["is_valid"] for r in rows)
        manifest["invalid"] = len(rows) - manifest["valid"]
        manifest["pairs"] = len({r["pair_id"] for r in rows})
        manifest["position_counts"] = dict(Counter(g["critical_step"] for g in groups))
        manifest["distinct_structure_groups"] = len(groups)
        manifest["structure_duplicate_candidates_rejected"] = rejected
        manifest["valid_terminal_end_quartets"] = sum(g["valid_end_is_terminal"] for g in groups)
        manifest["valid_nonterminal_end_quartets"] = sum(not g["valid_end_is_terminal"] for g in groups)
        (out / "protocol_groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.skip_tokenizer:
            manifest["tokenization"] = {"status": "SKIP"}
            manifest["status"] = "PREVIEW_ONLY_TOKENIZER_UNCHECKED"
        else:
            print("Checking tokenizer, four-cell input lengths and output budget (CPU only) ...", flush=True)
            manifest["tokenization"] = tokenize_checks(rows, args.model, args.max_length, args.max_new_tokens)
            manifest["status"] = "PASS_ALL_CHECKS" if manifest["tokenization"]["status"] == "PASS" else "NEEDS_REVIEW"
        name = "pilot.jsonl" if manifest["status"] == "PASS_ALL_CHECKS" else "pilot_draft.jsonl"
        with (out / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["dataset_path"] = str(out / name)
        manifest["dataset_sha256"] = sha256(out / name)
        manifest["protocol_groups_sha256"] = sha256(out / "protocol_groups.json")
        first = groups[0]["quartet_id"]
        example = [r for r in rows if r["quartet_id"] == first]
        text = ["First quartet for manual inspection. Metadata is not part of the model prompt."]
        for row in sorted(example, key=lambda r: (r["rule_condition"], r["history_condition"])):
            text.extend(["", row["trace_id"], row["messages"][1]["content"], "REFERENCE (never included in prompt):", row["messages"][-1]["content"]])
        (out / "example_quartet.txt").write_text("\n".join(text), encoding="utf-8")
    except Exception as exc:
        manifest.update({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = ["=== E1 PILOT DATA SUMMARY ===", "status: " + manifest["status"],
               f"quartets: {manifest.get('quartets', 0)} / 24", f"rows: {manifest.get('rows', 0)} / 96",
               f"valid / invalid: {manifest.get('valid', 0)} / {manifest.get('invalid', 0)}",
               f"validated pair definitions: {manifest.get('pairs', 0)} / 48",
               "critical positions (quartets): " + str(manifest.get("position_counts", {})),
               "interpreter crosscheck: " + str(manifest.get("reference_crosscheck", {}).get("status", "NOT_COMPLETED")),
               "distinct within-pilot structure groups: " + str(manifest.get("distinct_structure_groups", 0))]
    tok = manifest.get("tokenization", {})
    summary.append("tokenizer: " + tok.get("status", "NOT_COMPLETED"))
    for key in ("equal_prompt_length_quartets", "max_prompt_tokens", "max_reference_answer_tokens"):
        if key in tok:
            summary.append(key + ": " + str(tok[key]))
    if tok.get("failures"):
        summary.append("first issues: " + str(tok["failures"][:4]))
    if "error" in manifest:
        summary.append("error: " + manifest["error"])
    summary.append("E0 report bound: " + str(isinstance(manifest["e0_binding"], dict)))
    summary.append("Pilot generation only; no model results or confirmatory claims.")
    if "dataset_path" in manifest:
        summary.append("Dataset: " + manifest["dataset_path"])
    summary.append("Saved: " + str(out / "manifest.json"))
    text = "\n".join(summary) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
