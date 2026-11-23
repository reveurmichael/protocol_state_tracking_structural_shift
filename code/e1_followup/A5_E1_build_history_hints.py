"""Build matched full-history state-hint and initial-state-reminder controls.

Both conditions retain all 96 original pilot inputs, protocol tables, complete
event histories, system messages and exact reference answers. Only a common
note is appended: state after k-1 events (oracle) or after 0 events (initial
state already given in the original input). Token lengths must match between
conditions for every source cell and within every quartet. No token padding,
sample selection, inference, training, or modification of earlier artifacts.

Upload beside the previous A5 scripts. Source runs are resolved from the frozen
paired-comparison report. A successful build publishes two 96-row datasets and
an optional sequential run script; it never launches GPU work itself.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace


CONDITIONS = ("initial_hint", "state_hint")
BUILDER = "A5_E1_build_pilot.py"
LOOKUP_BUILDER = "A5_E1_build_lookup_control.py"
RUNNER = "A5_E1_run_pilot_v2.py"
SCORER = "A5_E0_2b_score_audit.py"
AUDITOR = "A5_E1_analyze_pilot.py"
COMPARATOR = "A5_E1_compare_lookup.py"
NOTE_TEMPLATE = (
    "\n\nSTATE NOTE:\n"
    "The state after processing the first {after_events} events of TRACE is {state}.\n"
    "This note does not reset execution. Evaluate the original TRACE and return the complete requested JSON."
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_hint_row(source, condition, builder):
    if condition not in CONDITIONS:
        raise ValueError("Unknown hint condition")
    events, protocol = source["trace_events"], source["protocol"]
    k = source["critical_step"]
    if len(events) != k or k not in (2, 4, 8):
        raise ValueError("Expected original pilot critical positions 2, 4, 8")
    if builder.reference_execute(protocol, events) != source["label"]:
        raise ValueError("Original label does not match independent replay")
    if len(source["messages"]) != 3 or [m["role"] for m in source["messages"]] != ["system", "user", "assistant"]:
        raise ValueError("Unexpected original message structure")
    if source["messages"][1]["content"] != builder.render_independent(protocol, events):
        raise ValueError("Original user input differs from frozen protocol rendering")
    if json.loads(source["messages"][2]["content"]) != source["label"]:
        raise ValueError("Original reference answer mismatch")
    prefix = builder.reference_execute(protocol, events[:-1])
    if not prefix["is_valid"] or len(prefix["state_changes"]) != k - 1:
        raise ValueError("The pre-query prefix must be legal")
    state = prefix["state_changes"][-1]["to"] if condition == "state_hint" else protocol["initial_state"]
    after = k - 1 if condition == "state_hint" else 0
    suffix = NOTE_TEMPLATE.format(after_events=after, state=state)
    row = deepcopy(source)
    row.update({
        "id": source["trace_id"] + "_" + condition + "__compact_delta",
        "trace_id": source["trace_id"] + "_" + condition,
        "quartet_id": source["quartet_id"] + "_" + condition,
        "pair_id": source["pair_id"] + "_" + condition,
        "source_trace_id": source["trace_id"], "source_quartet_id": source["quartet_id"],
        "source_critical_step": k, "split": "mechanistic_pilot_full_history_hints",
        "hint_condition": condition, "hint_after_events": after, "hint_state": state,
        "oracle_prequery_state_supplied": condition == "state_hint",
        "metadata_policy": "Only messages[:-1] enter the model. The appended true state note is intentional auxiliary information. Labels, condition names and metadata are not supplied.",
    })
    row["messages"][1]["content"] += suffix
    return row


def validate_arms(source_rows, arms, builder):
    if set(arms) != set(CONDITIONS) or len(source_rows) != 96:
        raise ValueError("Expected both predeclared conditions and 96 source cells")
    source_map = {r["trace_id"]: r for r in source_rows}
    if len(source_map) != 96:
        raise ValueError("Source IDs are not unique")
    pair_map = {}
    for condition in CONDITIONS:
        rows = arms[condition]
        if len(rows) != 96 or {r["source_trace_id"] for r in rows} != set(source_map):
            raise ValueError("Incomplete or selected source coverage: " + condition)
        builder.audit_rows(rows)
        for row in rows:
            source = source_map[row["source_trace_id"]]
            if row != make_hint_row(source, condition, builder):
                raise ValueError("Undeclared transformation or wrong state note")
            for key in ("protocol", "trace_events", "label", "canonical_family_id", "critical_step",
                        "rule_condition", "history_condition", "protocol_id"):
                if row[key] != source[key]:
                    raise ValueError("Full-history/target property changed: " + key)
            if row["messages"][0] != source["messages"][0] or row["messages"][2] != source["messages"][2]:
                raise ValueError("System prompt or reference answer changed")
            pair_map.setdefault(row["source_trace_id"], {})[condition] = row
    groups = defaultdict(list)
    same_state_values = []
    for sid, cells in pair_map.items():
        a, b = cells["initial_hint"], cells["state_hint"]
        if a["hint_state"] == b["hint_state"]:
            same_state_values.append(sid)
        if a["label"] != b["label"] or a["messages"][2] != b["messages"][2]:
            raise ValueError("Between-condition reference differs")
        groups[a["source_quartet_id"]].append(sid)
    if len(groups) != 24 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Source protocol clusters changed")
    for condition in CONDITIONS:
        grouped = defaultdict(dict)
        for row in arms[condition]:
            grouped[row["source_quartet_id"]][(row["rule_condition"], row["history_condition"])] = row
        for cells in grouped.values():
            for history in ("h0", "h1"):
                if cells[("A", history)]["hint_state"] != cells[("B", history)]["hint_state"]:
                    raise ValueError("Rule variant changed the pre-query state note")
            if condition == "initial_hint" and len({r["hint_state"] for r in cells.values()}) != 1:
                raise ValueError("Initial-state reminder should be the same across four cells")
            if condition == "state_hint" and cells[("A", "h0")]["hint_state"] == cells[("A", "h1")]["hint_state"]:
                raise ValueError("Source histories did not reach distinct pre-query states")
    return {"status": "PASS", "conditions": 2, "source_cells": 96, "derived_rows": 192,
            "source_quartets": 24, "all_histories_unchanged": True, "all_rule_tables_unchanged": True,
            "all_reference_messages_byte_equal": True, "all_state_notes_true": True,
            "initial_equals_prequery_state_count": len(same_state_values),
            "initial_equals_prequery_state_source_ids": same_state_values}


def project_crosscheck(source_rows, arms):
    from protocol_state_tracking.models import Protocol
    from protocol_state_tracking.interpreter import ProtocolInterpreter
    from protocol_state_tracking.rendering import render_input, render_target
    sources = {r["trace_id"]: r for r in source_rows}
    for condition in CONDITIONS:
        for row in arms[condition]:
            source = sources[row["source_trace_id"]]
            protocol = Protocol(**row["protocol"])
            interpreter = ProtocolInterpreter(protocol)
            trace = interpreter.execute(events=row["trace_events"], trace_id=row["trace_id"],
                                        generator_seed=protocol.generator_seed)
            if render_target(trace, "compact_delta") != source["label"]:
                raise ValueError("Project reference execution differs")
            original = render_input(protocol, trace)
            if original != source["messages"][1]["content"]:
                raise ValueError("Project source rendering differs")
            if row["hint_after_events"] == 0:
                actual = protocol.initial_state
            else:
                prefix = interpreter.execute(events=row["trace_events"][:row["hint_after_events"]],
                    trace_id=row["trace_id"] + "_prefix_check", generator_seed=protocol.generator_seed)
                if not prefix.is_valid:
                    raise ValueError("Hint prefix is not legal")
                actual = prefix.states[-1]
            if actual != row["hint_state"]:
                raise ValueError("Project interpreter rejects supplied state note")
            expected = original + NOTE_TEMPLATE.format(after_events=row["hint_after_events"], state=row["hint_state"])
            if row["messages"][1]["content"] != expected:
                raise ValueError("Hint placement/template mismatch")
    return {"status": "PASS", "reference_and_note_checks": 192, "project_rendering_checks": 192}


def check_cross_condition_tokens(arms, tokenization):
    if any(tokenization[c].get("status") != "PASS" for c in CONDITIONS):
        return {"status": "NEEDS_REVIEW", "reason": "within-condition tokenizer checks did not pass"}
    by_condition = {}
    for c in CONDITIONS:
        index = {r["trace_id"]: r["source_trace_id"] for r in arms[c]}
        details = tokenization[c]["details"]
        if len(details) != 96 or {v["trace_id"] for v in details} != set(index):
            raise ValueError("Token audit coverage mismatch")
        by_condition[c] = {index[v["trace_id"]]: v for v in details}
    failures = []
    keys = ("prompt_tokens", "diagnostic_prefix_tokens", "reference_answer_tokens", "candidate_suffix_ids")
    for sid, a in by_condition["initial_hint"].items():
        b = by_condition["state_hint"][sid]
        different = [key for key in keys if a[key] != b[key]]
        if different:
            failures.append({"source_trace_id": sid, "different_fields": different})
    return {"status": "PASS" if not failures else "NEEDS_REVIEW", "paired_inputs_checked": 96,
            "exact_length_matched_pairs": 96 - len(failures), "failures": failures,
            "policy": "No padding or sample dropping; unmatched lengths block ready publication"}


def load_sources(args, helper_dir, builder):
    comparison_file = args.comparison_dir / "report.json"
    report = read_json(comparison_file)
    if report.get("status") != "PASS_DESCRIPTIVE_PAIRED_COMPARISON":
        raise ValueError("A completed paired comparison is required")
    if builder.sha256(helper_dir / COMPARATOR) != report["script_sha256"]:
        raise ValueError("Comparison helper differs from frozen paired report")
    print("Checking frozen paired-comparison inputs ...", flush=True)
    for path, digest in report["source_sha256"].items():
        if builder.sha256(path) != digest:
            raise ValueError("A paired-comparison input changed: " + path)
    source_run, lookup_run = Path(report["source_run"]), Path(report["lookup_run"])
    lookup_cfg = read_json(lookup_run / "run_config.json")
    if lookup_cfg["config_hash"] != report["lookup_config_hash"]:
        raise ValueError("Lookup configuration binding differs")
    lookup_manifest = read_json(Path(lookup_cfg["configuration"]["pilot_dir"]) / "manifest.json")
    if builder.sha256(helper_dir / LOOKUP_BUILDER) != lookup_manifest["script_sha256"]:
        raise ValueError("Lookup builder differs from frozen source")
    lookup_builder = load_module("history_hints_lookup_helper", helper_dir / LOOKUP_BUILDER)
    source_args = SimpleNamespace(source_run=source_run,
        audit_dir=Path(lookup_manifest["source"]["audit_report_path"]).parent, root=args.root)
    cfg, manifest, rows, binding, runner, scorer = lookup_builder.check_sources(source_args, helper_dir)
    if binding["run_config_hash"] != report["source_config_hash"]:
        raise ValueError("Original run differs from paired comparison")
    if set(report["models"]) != set(runner.MODEL_IDS):
        raise ValueError("Paired report must cover all six models")
    source = {"comparison_report": str(comparison_file), "comparison_sha256": builder.sha256(comparison_file),
              "comparison_inputs_reverified": True, "original": binding,
              "lookup_run": str(lookup_run), "lookup_config_hash": lookup_cfg["config_hash"]}
    return cfg, manifest, rows, source, runner, scorer, report["source_sha256"]


def publish(out, source_rows, arms, tokens, cross_tokens, context, runner, builder, scorer, helper_dir):
    ready = all(tokens[c].get("status") == "PASS" for c in CONDITIONS) and cross_tokens.get("status") == "PASS"
    preview = all(tokens[c].get("status") == "SKIP_PREVIEW_ONLY" for c in CONDITIONS)
    status = "PASS_ALL_CHECKS" if ready else "PREVIEW_ONLY_TOKENIZER_UNCHECKED" if preview else "NEEDS_REVIEW"
    out.mkdir(parents=True, exist_ok=False)
    cfg, original_manifest = context["config"], context["original_manifest"]
    design = {
        "stage": "E1c_full_history_paired_state_hints", "status": status,
        "script_sha256": builder.sha256(__file__), "source": context["source"],
        "conditions": list(CONDITIONS), "source_cells": 96, "source_quartets": 24, "derived_rows": 192,
        "condition_axis": "extra_true_prequery_state_vs_repeated_true_initial_state",
        "note_template": NOTE_TEMPLATE, "transformation_checks": context["transformation"],
        "reference_crosscheck": context["reference"], "cross_condition_tokenization": cross_tokens,
        "self_tests": context["self_tests"], "inference_performed": False,
        "frozen_analysis_plan": {
            "primary_comparison": "state_hint minus initial_hint, paired by source_trace_id, per training run",
            "primary_behavior_endpoint": "native semantic validity accuracy on all 96 inputs",
            "required_companion_endpoints": ["strict complete-output accuracy on unchanged targets", "semantic records/joint accuracy",
                "FR on all 48 valid inputs", "FA on all 48 invalid inputs", "unscored/parse failures in denominators"],
            "diagnostic": "retain full true,/false, margin; report Boolean-token contrast, Q4, separation and B separately",
            "baseline_comparisons": "both hints vs frozen original no-hint task; lookup task contextual only because its target differs",
            "protocol_unit": "24 original source groups; all derived versions stay together; positions are descriptive strata",
            "model_scope": list(runner.MODEL_IDS), "sample_selection": "all 96 cells; no outcome-based filtering",
            "formal_tests": "none planned for this exploratory pilot", "head_selection": "none",
        },
        "limitations": [
            "Both notes are true. initial_hint repeats already visible initial state; it is an active control, not an inert placebo",
            "Oracle state is additional information derived from the reference interpreter; improvement does not prove original internal state representation",
            "Full protocol/history/answers are unchanged; note step index and state content differ, so this is not an isolated neural memory intervention",
            "Token-length matching controls token count, not semantic equivalence of the two notes",
            "D under state_hint includes explicitly supplied state information; do not label it autonomous history tracking",
            "No target schema reminder or stop-on-invalid instruction is added selectively to fix seed44; common output instruction is identical in both arms",
            "No-hint baseline comes from the completed run; new prompt conditions are pilot extensions, not independent confirmation",
        ],
        "datasets": {},
    }
    helper_hashes = {name: builder.sha256(helper_dir / name) for name in
                     (BUILDER, LOOKUP_BUILDER, RUNNER, SCORER, AUDITOR, COMPARATOR)}
    for c in CONDITIONS:
        folder = out / c
        folder.mkdir()
        filename = "pilot.jsonl" if ready else "pilot_draft.jsonl"
        path = folder / filename
        with path.open("x", encoding="utf-8") as f:
            for row in arms[c]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {
            "stage": design["stage"], "condition": c, "status": status,
            "script_sha256": design["script_sha256"], "helper_hashes": helper_hashes,
            "source": context["source"], "e0_binding": original_manifest["e0_binding"],
            "code_hashes": original_manifest["code_hashes"], "input_budget": 1024, "generation_budget": 256,
            "rows": 96, "quartets": 24, "pairs": 48, "valid": 48, "invalid": 48,
            "position_counts": {str(k): 8 for k in (2, 4, 8)},
            "model_inference_performed": False, "original_histories_and_targets_unchanged": True,
            "tokenization": tokens[c], "cross_condition_tokenization": cross_tokens,
            "reference_crosscheck": context["reference"], "transformation_checks": context["transformation"],
            "frozen_analysis_plan": design["frozen_analysis_plan"], "scope": design["limitations"],
            "dataset_path": str(path), "dataset_sha256": builder.sha256(path),
        }
        manifest_path = folder / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if ready:
            _, checked = runner.load_pilot(folder, scorer)
            if len(checked) != 96:
                raise ValueError("Frozen runner compatibility check failed")
        design["datasets"][c] = {"path": str(path), "sha256": builder.sha256(path),
                                   "manifest_sha256": builder.sha256(manifest_path)}
    by_condition = {c: {r["source_trace_id"]: r for r in arms[c]} for c in CONDITIONS}
    pair_map = [{"source_trace_id": r["trace_id"], "source_quartet_id": r["quartet_id"],
                 "canonical_family_id": r["canonical_family_id"], "source_critical_step": r["critical_step"],
                 **{c + "_trace_id": by_condition[c][r["trace_id"]]["trace_id"] for c in CONDITIONS}}
                for r in source_rows]
    (out / "pairs.json").write_text(json.dumps(pair_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    design["pairs_sha256"] = builder.sha256(out / "pairs.json")
    (out / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    first = source_rows[0]["quartet_id"]
    example = ["Same full history and reference; different true state note. Labels below are NEVER model input."]
    for row in sorted((r for r in source_rows if r["quartet_id"] == first), key=lambda r: (r["rule_condition"], r["history_condition"])):
        example += ["", "SOURCE " + row["trace_id"], row["messages"][1]["content"]]
        for c in CONDITIONS:
            dr = by_condition[c][row["trace_id"]]
            example += ["ADDED NOTE (" + c + ")", dr["messages"][1]["content"][len(row["messages"][1]["content"]):]]
        example += ["UNCHANGED REFERENCE:", row["messages"][2]["content"]]
    (out / "example_paired_quartet.txt").write_text("\n".join(example) + "\n", encoding="utf-8")
    if ready:
        commands = []
        for c in CONDITIONS:
            command = [sys.executable, "-u", str(helper_dir / RUNNER), "--root", context["root"],
                       "--pilot-dir", str(out / c), "--output-dir", str(out / (c + "_behavior")),
                       "--models", *runner.MODEL_IDS]
            line = shlex.join(command)
            (out / c / "run_command.txt").write_text(line + "\n", encoding="utf-8")
            commands.append(line)
        launch = ["#!/usr/bin/env bash", "set -euo pipefail",
                  'printf "%s\\n" "E1c: two full-history hint conditions; sequential GPU use."']
        launch.extend(commands)
        launch.append('printf "%s\\n" "E1c conditions complete. Compare state_hint against initial_hint."')
        (out / "run_both.sh").write_text("\n".join(launch) + "\n", encoding="utf-8")
    summary = ["=== E1c FULL-HISTORY HINT DATA SUMMARY ===", "status: " + status,
               "conditions: initial_hint, state_hint", "source coverage per condition: 96/96; 24/24 quartets",
               "total derived inputs: 192; valid/invalid per condition: 48/48",
               "full histories, rules, system prompts and reference answers: unchanged",
               "state notes checked against project interpreter: 192/192",
               "main comparison: state_hint vs initial_hint; both preserve complete-output requirements"]
    for c in CONDITIONS:
        t = tokens[c]
        summary.append(f"{c}: tokenizer={t['status']} max_prompt={t.get('max_prompt_tokens', 'NA')} "
                       f"max_answer={t.get('max_reference_answer_tokens', 'NA')} equal_quartets={t.get('equal_prompt_length_quartets', 'NA')}")
        if t.get("failures"):
            summary.append("First tokenizer issues: " + str(t["failures"][:2]))
    summary += ["cross-condition token lengths: " + cross_tokens["status"],
                "exactly matched source pairs: " + str(cross_tokens.get("exact_length_matched_pairs", "NA")) + "/96",
                "Oracle-state aid only; no mechanistic or confirmatory claim. No GPU inference performed.",
                "Saved: " + str(out / "design.json")]
    if ready:
        summary.append("Optional sequential launch: bash " + str(out / "run_both.sh"))
    text = "\n".join(summary) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return design


def self_test(builder):
    groups, _ = builder.build_groups(builder.SEED)
    sources = []
    for g in groups:
        for rule in ("A", "B"):
            for history in ("h0", "h1"):
                protocol = g["protocols"][rule]
                events = g["histories"][history] + [g["query_event"]]
                label = builder.reference_execute(protocol, events)
                tid = f"{g['quartet_id']}_{rule}_{history}"
                sources.append({"id": tid + "__compact_delta", "trace_id": tid,
                    "protocol_id": protocol["protocol_id"], "quartet_id": g["quartet_id"],
                    "pair_id": g["quartet_id"] + "_" + rule, "canonical_family_id": g["canonical_family_id"],
                    "critical_step": g["critical_step"], "rule_condition": rule, "history_condition": history,
                    "protocol": protocol, "trace_events": events, "label": label,
                    "messages": [{"role": "system", "content": "SYNTHETIC SELF TEST"},
                        {"role": "user", "content": builder.render_independent(protocol, events)},
                        {"role": "assistant", "content": json.dumps(label, separators=(",", ":"))}]})
    unchanged = deepcopy(sources)
    arms = {c: [make_hint_row(s, c, builder) for s in sources] for c in CONDITIONS}
    valid = validate_arms(sources, arms, builder)
    if sources != unchanged or valid["derived_rows"] != 192:
        raise AssertionError("Source modification or incomplete transformation")
    bad = deepcopy(arms)
    bad["state_hint"][0]["hint_state"] = "WRONG_STATE"
    try:
        validate_arms(sources, bad, builder)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong state note accepted")
    bad = deepcopy(arms)
    bad["initial_hint"][0]["messages"][2]["content"] += " "
    try:
        validate_arms(sources, bad, builder)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed reference formatting accepted")
    print("Hint self-tests: PASS (192 cells, full-history/answer preservation, correct notes, invalid mutation rejection)", flush=True)
    return {"status": "PASS", "constructed_rows": 192, "model_results": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-tokenizer", action="store_true", help="Preview only; does not publish runnable datasets")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    helper_dir = Path(__file__).resolve().parent
    builder = load_module("history_hints_original_builder", helper_dir / BUILDER)
    tests = self_test(builder)
    if args.self_test:
        return 0
    if args.comparison_dir is None:
        parser.error("--comparison-dir is required")
    args.comparison_dir, args.root = args.comparison_dir.resolve(), args.root.resolve()
    if args.output_dir and args.output_dir.exists():
        raise ValueError("Output directory already exists; preserve it and choose a new directory")
    cfg, original_manifest, source_rows, source, runner, scorer, hashes = load_sources(args, helper_dir, builder)
    arms = {c: [make_hint_row(r, c, builder) for r in source_rows] for c in CONDITIONS}
    transformation = validate_arms(source_rows, arms, builder)
    sys.path.insert(0, str(args.root / "src"))
    print("Checking original references and both true state notes with project interpreter ...", flush=True)
    reference = project_crosscheck(source_rows, arms)
    if args.skip_tokenizer:
        tokens = {c: {"status": "SKIP_PREVIEW_ONLY"} for c in CONDITIONS}
        cross_tokens = {"status": "SKIP_PREVIEW_ONLY"}
    else:
        tokens = {}
        for c in CONDITIONS:
            print("Checking tokenizer and budgets: " + c + " (CPU only) ...", flush=True)
            tokens[c] = builder.tokenize_checks(arms[c], Path(cfg["model_path"]), 1024, 256)
        cross_tokens = check_cross_condition_tokens(arms, tokens)
    # Confirm no frozen source changed during generation.
    for path, digest in hashes.items():
        if builder.sha256(path) != digest:
            raise ValueError("Source input changed during build: " + path)
    if args.output_dir:
        out = args.output_dir.resolve()
    else:
        parent = args.comparison_dir.parent
        # Reserve a unique container, then publish into a new child directory.
        container = Path(tempfile.mkdtemp(prefix="e1c_hints_", dir=str(parent)))
        out = container / "data"
    context = {"config": cfg, "original_manifest": original_manifest, "source": source,
               "root": str(args.root), "self_tests": tests, "transformation": transformation, "reference": reference}
    design = publish(out, source_rows, arms, tokens, cross_tokens, context, runner, builder, scorer, helper_dir)
    return 0 if design["status"] == "PASS_ALL_CHECKS" or args.skip_tokenizer else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, AssertionError, TypeError, ImportError) as exc:
        print(f"HINT BUILD STOPPED: {type(exc).__name__}: {exc}\nOriginal datasets and results were not modified.", file=sys.stderr)
        raise SystemExit(1)
