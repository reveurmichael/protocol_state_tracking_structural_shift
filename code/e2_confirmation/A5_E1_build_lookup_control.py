"""Build a matched one-event rule-lookup control for the completed A5 pilot.

The reference state before the final event is explicitly supplied as the new
initial state. This is an oracle-state auxiliary task, NOT ordinary historical
state tracking or a repair of the original predictions. All 96 source cells
are retained. Rule tables, names, ordering, visible protocol IDs and system
messages stay identical. No model inference or training is performed.

Keep A5_E1_build_pilot.py, A5_E1_run_pilot_v2.py and
A5_E0_2b_score_audit.py beside this script. The existing runner can evaluate the
new pilot.jsonl; its D must be called D_lookup for this condition because the
h0/h1 metadata refer to source histories, not histories supplied to the model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import tempfile


BUILDER = "A5_E1_build_pilot.py"
RUNNER = "A5_E1_run_pilot_v2.py"
SCORER = "A5_E0_2b_score_audit.py"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_lookup_row(source, builder):
    """Deterministic transformation using every source, independent of model scores."""
    events, protocol = source["trace_events"], source["protocol"]
    if len(events) < 2 or source["critical_step"] != len(events):
        raise ValueError("Expected the source quartet's last event to be critical")
    replay = builder.reference_execute(protocol, events)
    if replay != source["label"]:
        raise ValueError("Source label disagrees with independent interpreter")
    prefix = builder.reference_execute(protocol, events[:-1])
    if not prefix["is_valid"] or len(prefix["state_changes"]) != len(events) - 1:
        raise ValueError("Source prefix must be entirely legal")
    given_state = prefix["state_changes"][-1]["to"]
    changed = deepcopy(protocol)
    changed["initial_state"] = given_state
    label = builder.reference_execute(changed, events[-1:])
    if label["is_valid"] is not replay["is_valid"]:
        raise ValueError("One-event lookup changed the original final-event validity")
    if label["is_valid"]:
        expected = deepcopy(replay["state_changes"][-1])
        expected["step"] = 1
        if label["state_changes"] != [expected] or label["first_invalid_step"] is not None:
            raise ValueError("Valid lookup target is not the reindexed original final transition")
    elif label["state_changes"] != [] or label["first_invalid_step"] != 1:
        raise ValueError("Invalid one-event target must have empty records and first_invalid_step=1")
    if {k: v for k, v in changed.items() if k != "initial_state"} != {
            k: v for k, v in protocol.items() if k != "initial_state"}:
        raise ValueError("Transformation changed more than protocol initial_state")
    gid, tid = source["quartet_id"] + "_lookup", source["trace_id"] + "_lookup"
    return {
        "id": tid + "__compact_delta", "trace_id": tid,
        "protocol_id": changed["protocol_id"], "quartet_id": gid,
        "pair_id": source["pair_id"] + "_lookup",
        "canonical_family_id": source["canonical_family_id"],
        "split": "mechanistic_pilot_oracle_state_lookup",
        "rule_condition": source["rule_condition"], "history_condition": source["history_condition"],
        "condition_axis": "rule_table_x_explicit_reference_start_state",
        "critical_step": 1, "source_critical_step": source["critical_step"],
        "source_trace_id": source["trace_id"], "source_quartet_id": source["quartet_id"],
        "reference_state_supplied_in_input": given_state,
        "protocol": changed, "trace_events": events[-1:], "label": label,
        "messages": [deepcopy(source["messages"][0]),
                     {"role": "user", "content": builder.render_independent(changed, events[-1:])},
                     {"role": "assistant", "content": json.dumps(label, ensure_ascii=False, separators=(",", ":"))}],
        "metadata_policy": "Only messages[:-1] enter the model. Unlike the original task, the reference current state is explicitly supplied as initial_state. No target record or validity is supplied.",
    }


def validate_transformation(source_rows, rows, builder):
    if len(source_rows) != 96 or len(rows) != 96:
        raise ValueError("Must retain all 96 source cells without model-based selection")
    if len({r["source_trace_id"] for r in rows}) != 96:
        raise ValueError("Duplicate source coverage")
    originals = {r["trace_id"]: r for r in source_rows}
    if set(originals) != {r["source_trace_id"] for r in rows}:
        raise ValueError("Source coverage changed")
    groups = defaultdict(list)
    for row in rows:
        original = originals[row["source_trace_id"]]
        if row != make_lookup_row(original, builder):
            raise ValueError("Derived row differs from declared transformation")
        if row["canonical_family_id"] != original["canonical_family_id"]:
            raise ValueError("Derived task must retain its source protocol cluster")
        groups[row["quartet_id"]].append(row)
    checks = builder.audit_rows(rows)
    for group in groups.values():
        cells = {(r["rule_condition"], r["history_condition"]): r for r in group}
        states = {h: cells[("A", h)]["protocol"]["initial_state"] for h in ("h0", "h1")}
        if states["h0"] == states["h1"]:
            raise ValueError("Source histories did not reach different states")
        if len({r["trace_events"][0] for r in group}) != 1:
            raise ValueError("Lookup event differs between quartet cells")
        for (rule, history), row in cells.items():
            if row["protocol"]["initial_state"] != states[history]:
                raise ValueError("Rule variant changed the supplied state")
            if row["label"]["is_valid"] is not ((rule == "A") == (history == "h0")):
                raise ValueError("Lookup truth table is not TFFT")
        for rule in ("A", "B"):
            p0, p1 = (cells[(rule, h)]["protocol"] for h in ("h0", "h1"))
            if {k: v for k, v in p0.items() if k != "initial_state"} != {
                    k: v for k, v in p1.items() if k != "initial_state"}:
                raise ValueError("Within-rule lookup pair changes more than the starting state")
    checks.update(source_cells_retained=96, semantic_validity_preserved=96,
                  rule_tables_and_names_unchanged=96, supplied_state_verified=96)
    return checks


def project_crosscheck(rows):
    from protocol_state_tracking.models import Protocol
    from protocol_state_tracking.interpreter import ProtocolInterpreter
    from protocol_state_tracking.rendering import render_input, render_target
    for row in rows:
        protocol = Protocol(**row["protocol"])
        trace = ProtocolInterpreter(protocol).execute(events=row["trace_events"],
                    trace_id=row["trace_id"], generator_seed=protocol.generator_seed)
        if render_target(trace, "compact_delta") != row["label"]:
            raise ValueError("Project interpreter disagrees: " + row["trace_id"])
        if render_input(protocol, trace) != row["messages"][1]["content"]:
            raise ValueError("Project input renderer disagrees: " + row["trace_id"])
    return {"status": "PASS", "passed": len(rows), "total": len(rows)}


def self_test(builder):
    groups, _ = builder.build_groups(builder.SEED)
    source_rows = []
    for g in groups:
        for rule in ("A", "B"):
            for history in ("h0", "h1"):
                events = g["histories"][history] + [g["query_event"]]
                tid = f"{g['quartet_id']}_{rule}_{history}"
                label = builder.reference_execute(g["protocols"][rule], events)
                source_rows.append({"trace_id": tid, "quartet_id": g["quartet_id"],
                    "pair_id": g["quartet_id"] + "_" + rule,
                    "canonical_family_id": g["canonical_family_id"], "critical_step": g["critical_step"],
                    "rule_condition": rule, "history_condition": history,
                    "protocol": g["protocols"][rule], "trace_events": events, "label": label,
                    "messages": [{"role": "system", "content": "SYNTHETIC SELF TEST"}]})
    source_copy = deepcopy(source_rows)
    rows = [make_lookup_row(r, builder) for r in source_rows]
    validate_transformation(source_rows, rows, builder)
    if source_rows != source_copy:
        raise AssertionError("Transformation modified its source")
    if sum(r["label"]["is_valid"] for r in rows) != 48:
        raise AssertionError("Class balance changed")
    if not all(r["label"]["state_changes"] == [] for r in rows if not r["label"]["is_valid"]):
        raise AssertionError("Invalid first-event empty-prefix handling failed")
    bad = deepcopy(rows); bad[0]["protocol"]["transitions"].reverse()
    try:
        validate_transformation(source_rows, bad, builder)
    except ValueError:
        pass
    else:
        raise AssertionError("Undeclared rule-layout change accepted")
    bad_source = deepcopy(source_rows[0]); bad_source["label"]["is_valid"] = not bad_source["label"]["is_valid"]
    try:
        make_lookup_row(bad_source, builder)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong source label accepted")
    print("Lookup self-tests: PASS (96 cells, preserved rules/labels, empty-prefix cases, source immutability and mutation rejection)", flush=True)
    return {"status": "PASS", "constructed_cells": 96, "model_results": False}


def check_sources(args, helper_dir):
    config_file = args.source_run / "run_config.json"
    saved = read_json(config_file)
    cfg = saved["configuration"]
    pilot_dir = Path(cfg["pilot_dir"])
    manifest_file = pilot_dir / "manifest.json"
    manifest = read_json(manifest_file)
    for name, expected in ((RUNNER, cfg["script_sha256"]), (SCORER, cfg["scorer_sha256"]),
                           (BUILDER, manifest["script_sha256"])):
        if sha256(helper_dir / name) != expected:
            raise ValueError("Helper differs from frozen source experiment: " + name)
    runner = load_module("a5_lookup_source_runner", helper_dir / RUNNER)
    scorer = load_module("a5_lookup_source_scorer", helper_dir / SCORER)
    if runner.object_hash(cfg) != saved["config_hash"]:
        raise ValueError("Source run configuration hash mismatch")
    if sha256(manifest_file) != cfg["pilot_manifest_sha256"] or sha256(pilot_dir / "pilot.jsonl") != cfg["pilot_sha256"]:
        raise ValueError("Source pilot changed since evaluation")
    _, source_rows = runner.load_pilot(pilot_dir, scorer)
    audit_file = args.audit_dir / "report.json"
    audit = read_json(audit_file)
    if audit.get("status") != "PASS_DESCRIPTIVE_AUDIT" or audit.get("run_config_hash") != saved["config_hash"]:
        raise ValueError("Audit does not belong to this completed source run")
    if set(audit.get("models", {})) != set(runner.MODEL_IDS) or set(cfg["models"]) != set(runner.MODEL_IDS):
        raise ValueError("Expected the completed base plus five adapter pilot")
    for path, expected in audit["source_sha256"].items():
        if sha256(path) != expected:
            raise ValueError("Frozen audit input changed: " + path)
    binding = manifest["e0_binding"]
    if sha256(binding["path"]) != binding["sha256"]:
        raise ValueError("Bound E0 report changed")
    e0 = read_json(binding["path"])
    if e0.get("overall_status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
        raise ValueError("E0 engineering report did not pass")
    if Path(e0["configuration"]["model"]).resolve() != Path(cfg["model_path"]).resolve():
        raise ValueError("Source model path differs from E0")
    for name, expected in e0["tokenizer_files"].items():
        if sha256(Path(cfg["model_path"]) / name) != expected:
            raise ValueError("Tokenizer/configuration changed: " + name)
    for name, expected in manifest["code_hashes"].items():
        if sha256(args.root / "src/protocol_state_tracking" / name) != expected:
            raise ValueError("Project reference implementation changed: " + name)
    source = {"run_dir": str(args.source_run), "run_config_sha256": sha256(config_file),
              "run_config_hash": saved["config_hash"], "pilot_dir": str(pilot_dir),
              "pilot_sha256": cfg["pilot_sha256"], "pilot_manifest_sha256": cfg["pilot_manifest_sha256"],
              "audit_report_path": str(audit_file), "audit_report_sha256": sha256(audit_file),
              "all_audit_source_hashes_verified": True}
    return cfg, manifest, source_rows, source, runner, scorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-tokenizer", action="store_true", help="Local preview only; never publishes pilot.jsonl")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    helper_dir = Path(__file__).resolve().parent
    builder = load_module("a5_lookup_builder", helper_dir / BUILDER)
    tests = self_test(builder)
    if args.self_test:
        return 0
    if args.source_run is None or args.audit_dir is None:
        parser.error("--source-run and --audit-dir are required")
    args.source_run, args.audit_dir, args.root = args.source_run.resolve(), args.audit_dir.resolve(), args.root.resolve()
    if args.output_dir and args.output_dir.exists():
        raise ValueError("Output directory already exists; select a new directory to preserve prior files")
    print("Checking source pilot, completed audit, E0 binding and reference code ...", flush=True)
    cfg, original_manifest, source_rows, source, runner, scorer = check_sources(args, helper_dir)
    rows = [make_lookup_row(r, builder) for r in source_rows]
    transformation = validate_transformation(source_rows, rows, builder)
    sys.path.insert(0, str(args.root / "src"))
    print("Crosschecking 96 one-event labels and rendered inputs with project interpreter ...", flush=True)
    reference = project_crosscheck(rows)
    print("Checking tokenizer and prompt/output budgets (CPU only) ...", flush=True)
    tokenization = ({"status": "SKIP_PREVIEW_ONLY"} if args.skip_tokenizer else
                    builder.tokenize_checks(rows, Path(cfg["model_path"]), 1024, 256))
    status = ("PREVIEW_ONLY_TOKENIZER_UNCHECKED" if args.skip_tokenizer else
              "PASS_ALL_CHECKS" if tokenization["status"] == "PASS" else "NEEDS_REVIEW")
    if args.output_dir:
        out = args.output_dir.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="e1_lookup_", dir=str(args.source_run.parent)))
    manifest = {
        "stage": "E1b_oracle_current_state_lookup_pilot", "status": status,
        "script_sha256": sha256(__file__), "self_tests": tests, "source": source,
        "helper_hashes": {name: sha256(helper_dir / name) for name in (BUILDER, RUNNER, SCORER)},
        "e0_binding": original_manifest["e0_binding"],
        "code_hashes": original_manifest["code_hashes"],
        "input_budget": 1024, "generation_budget": 256, "model_inference_performed": False,
        "quartets": 24, "rows": 96, "valid": 48, "invalid": 48, "pairs": 48,
        "position_counts": {"1": 24},
        "source_position_counts": dict(Counter(r["source_critical_step"] for r in rows if r["rule_condition"] == "A" and r["history_condition"] == "h0")),
        "pair_and_quartet_audit": transformation, "reference_crosscheck": reference,
        "tokenization": tokenization,
        "score_policy": {
            "original_full_candidate_margin": "Retain true, minus false, as recorded previously; label D as D_lookup here",
            "boolean_token_sensitivity": "Report first-token true/false contrast separately, without replacing original full-candidate scores",
            "native_output": "Same frozen strict and compatibility scorers; all 96 cells in denominators",
            "comparison": "Pair validity and decision changes by source_trace_id and cluster by source_quartet_id, per model",
            "complete_output": "Report within each task; shorter references make cross-task exact-match gains a different comparison",
        },
        "scope": [
            "Exploratory matched auxiliary control derived from ALL 24 original pilot protocol groups; not independent confirmation",
            "Explicitly supplies the reference pre-query state as both protocol and trace initial_state; omits preceding events",
            "Keeps state/event names, declarations, rule tables/order, visible protocol ID, terminal states and system prompt unchanged",
            "h0/h1 metadata identify source histories. Model sees different explicit initial states, NOT the original histories",
            "Any improvement reflects the combined provision of state and removal of history/output burden; it is not a pure memory-length causal effect",
            "Success does not prove the original model internally represented or used the correct current state",
            "Failure does not uniquely identify naming/layout effects; test those separately if needed",
            "Do not select confirmation protocols or heads from these outcomes; no thresholds fitted",
        ],
    }
    filename = "pilot.jsonl" if status == "PASS_ALL_CHECKS" else "pilot_draft.jsonl"
    dataset = out / filename
    with dataset.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest.update(dataset_path=str(dataset), dataset_sha256=sha256(dataset))
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if status == "PASS_ALL_CHECKS":
        # Check the existing runner's contract without importing torch or loading a model.
        _, ready_rows = runner.load_pilot(out, scorer)
        if len(ready_rows) != 96:
            raise ValueError("Runner compatibility check failed")
    first = rows[0]["quartet_id"]
    example = ["Oracle-state auxiliary task. Reference answer below is NEVER part of model input."]
    for row in sorted((r for r in rows if r["quartet_id"] == first), key=lambda r: (r["rule_condition"], r["history_condition"])):
        example.extend(["", row["trace_id"], "source=" + row["source_trace_id"],
                        row["messages"][1]["content"], "REFERENCE:", row["messages"][-1]["content"]])
    (out / "example_quartet.txt").write_text("\n".join(example) + "\n", encoding="utf-8")
    lines = ["=== E1b LOOKUP CONTROL DATA SUMMARY ===", "status: " + status,
             "source coverage: 96/96; source quartets: 24/24", "valid / invalid: 48 / 48",
             "all new traces have one event; invalid targets have empty state_changes and first_invalid_step=1",
             "rule tables, names, rule order and visible protocol IDs: unchanged",
             "explicit reference start state: supplied in all 96 inputs",
             "source-position strata (quartets): " + str(manifest["source_position_counts"]),
             "independent/project interpreter agreement: 96/96", "tokenizer: " + tokenization["status"]]
    for key in ("equal_prompt_length_quartets", "max_prompt_tokens", "max_reference_answer_tokens"):
        if key in tokenization:
            lines.append(key + ": " + str(tokenization[key]))
    if tokenization.get("failures"):
        lines.append("First tokenizer issues: " + str(tokenization["failures"][:3]))
    lines += ["Oracle-state lookup only; D here is D_lookup, not inferred-history sensitivity.",
              "No model inference; source results unchanged.", "Dataset: " + str(dataset), "Saved: " + str(out / "manifest.json")]
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    if status == "PASS_ALL_CHECKS":
        command = [sys.executable, str(helper_dir / RUNNER), "--root", str(args.root),
                   "--pilot-dir", str(out), "--output-dir", str(out.with_name(out.name + "_behavior")),
                   "--models", "base", "seed42", "seed43", "seed44", "seed45", "seed46"]
        (out / "run_command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0 if status == "PASS_ALL_CHECKS" or args.skip_tokenizer else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, AssertionError, TypeError, ImportError) as exc:
        print(f"LOOKUP BUILD STOPPED: {type(exc).__name__}: {exc}\nOriginal datasets and results were not modified.", file=sys.stderr)
        raise SystemExit(1)
