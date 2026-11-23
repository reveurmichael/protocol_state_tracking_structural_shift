"""Freeze new discovery/confirmation protocol instances; CPU only, no inference.

Keep the frozen A5_E1_build_pilot.py, A5_E1_build_lookup_control.py and
A5_E0_2b_score_audit.py beside this script. Bind to the completed E1c audit.
The old 96-row pilot runner is NOT compatible with these new dataset sizes.
Preview/mismatched tokenization never publishes inputs.jsonl or a READY marker.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import traceback

BUILDER = "A5_E1_build_pilot.py"
LOOKUP = "A5_E1_build_lookup_control.py"
SCORER = "A5_E0_2b_score_audit.py"
COMPARATOR = "A5_E1_compare_history_hints.py"
MODEL_IDS = {"base", "seed42", "seed43", "seed44", "seed45", "seed46"}
SPLITS = ("discovery", "confirmation")
ARMS = ("history", "lookup")
POSITIONS = (2, 4, 8)
GENERATOR_SEED = 2026110802
SPLIT_SEED = 2026110803


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def check_sources(audit_dir, root, helpers, builder):
    report_path = audit_dir / "report.json"
    report = read_json(report_path)
    if (report.get("status") != "PASS_DESCRIPTIVE_HINT_COMPARISON"
            or report.get("actual_token_lengths_match") is not True
            or set(report.get("models", {})) != MODEL_IDS):
        raise ValueError("Expected the completed, six-model E1c paired audit")
    if builder.sha256(helpers / COMPARATOR) != report["script_sha256"]:
        raise ValueError("E1c comparator differs from the completed audit")
    hashes = dict(report["source_sha256"])
    if not hashes:
        raise ValueError("Missing frozen audit source hashes")
    for path, digest in hashes.items():
        if builder.sha256(path) != digest:
            raise ValueError("Frozen E1 source changed: " + path)
    hashes[str(report_path)] = builder.sha256(report_path)
    run_dir = Path(report["run_dirs"]["no_hint"])
    saved = read_json(run_dir / "run_config.json")
    cfg = saved["configuration"]
    if builder.hash_obj(cfg) != saved["config_hash"] or set(cfg["models"]) != MODEL_IDS:
        raise ValueError("Original baseline configuration identity mismatch")
    pilot = Path(cfg["pilot_dir"])
    manifest = read_json(pilot / "manifest.json")
    if (manifest.get("status") != "PASS_ALL_CHECKS"
            or builder.sha256(pilot / "manifest.json") != cfg["pilot_manifest_sha256"]
            or builder.sha256(pilot / "pilot.jsonl") != cfg["pilot_sha256"]
            or builder.sha256(helpers / BUILDER) != manifest["script_sha256"]
            or builder.sha256(helpers / SCORER) != cfg["scorer_sha256"]):
        raise ValueError("Original pilot, generator or scorer changed")
    for name in (BUILDER, LOOKUP, SCORER):
        helper_path = (helpers / name).resolve()
        if hashes.get(str(helper_path)) != builder.sha256(helper_path):
            raise ValueError("Required helper was not bound to the E1c audit: " + name)
    e0_binding = manifest["e0_binding"]
    if builder.sha256(e0_binding["path"]) != e0_binding["sha256"]:
        raise ValueError("E0 report changed")
    e0 = read_json(e0_binding["path"])
    model = Path(cfg["model_path"])
    if (e0.get("overall_status") != "PASS_FOR_THIS_ENGINEERING_SCOPE"
            or Path(e0["configuration"]["model"]).resolve() != model.resolve()):
        raise ValueError("E0 model binding mismatch")
    for name, digest in e0["tokenizer_files"].items():
        path = model / name
        if builder.sha256(path) != digest:
            raise ValueError("Tokenizer/config changed: " + name)
        hashes[str(path)] = digest
    for name, digest in manifest["code_hashes"].items():
        path = root / "src/protocol_state_tracking" / name
        if builder.sha256(path) != digest:
            raise ValueError("Project interpreter/rendering code changed: " + name)
        hashes[str(path)] = digest
    train = root / "datasets/protocol_state_tracking_v1/chat/compact_delta/train.jsonl"
    if builder.sha256(train) != manifest["system_template_source_sha256"]:
        raise ValueError("Training source used to obtain the system message changed")
    system = builder.get_system_message(train)
    rows = read_rows(pilot / "pilot.jsonl")
    builder.audit_rows(rows)
    if {r["messages"][0]["content"] for r in rows} != {system}:
        raise ValueError("Pilot and training system messages differ")
    hashes[str(train)] = builder.sha256(train)
    return {"report_path": str(report_path), "report_sha256": builder.sha256(report_path),
            "no_hint_run": str(run_dir), "no_hint_config_hash": saved["config_hash"],
            "configuration": cfg, "pilot_manifest": manifest, "pilot_rows": rows,
            "source_sha256": hashes, "system": system}


def protocol_screen_keys(protocol, builder):
    # Rooted AND root-agnostic screening: differing initial states cannot move
    # the same entire rule graph into another split. Terminal markers remain.
    unrooted = deepcopy(protocol)
    unrooted["initial_state"] = None  # Hash-only representation, never model input.
    return {"rooted:" + builder.structure_fingerprint(protocol),
            "root_agnostic:" + builder.structure_fingerprint(unrooted)}


def group_screen_keys(group, builder):
    keys = set()
    for p in group["protocols"].values():
        keys.update(protocol_screen_keys(p, builder))
        for state in group["reference_states_before_query"].values():
            changed = deepcopy(p)
            changed["initial_state"] = state
            keys.update(protocol_screen_keys(changed, builder))
    return keys


def pilot_screen_keys(rows, builder):
    keys, done = set(), set()
    for row in rows:
        p = row["protocol"]
        key = builder.hash_obj(p)
        if key not in done:
            keys.update(protocol_screen_keys(p, builder)); done.add(key)
        replay = builder.reference_execute(p, row["trace_events"][:-1])
        changed = deepcopy(p)
        changed["initial_state"] = replay["state_changes"][-1]["to"]
        key = builder.hash_obj(changed)
        if key not in done:
            keys.update(protocol_screen_keys(changed, builder)); done.add(key)
    return keys


def generate_groups(builder, excluded, discovery_n, confirmation_n, seed, split_seed):
    if any(type(n) is not int or n <= 0 or n % 24 for n in (discovery_n, confirmation_n)):
        raise ValueError("Each split must have a positive multiple of 24 protocol groups")
    rng, assignment_rng = random.Random(seed), random.Random(split_seed)
    groups = {s: [] for s in SPLITS}
    seen = set(excluded)
    rejected = 0
    ordinal = 0
    for step in POSITIONS:
        for variant in range(8):
            assignments = (["discovery"] * (discovery_n // 24)
                           + ["confirmation"] * (confirmation_n // 24))
            assignment_rng.shuffle(assignments)
            for split in assignments:
                ordinal += 1
                for _ in range(1000):
                    g = builder.make_group(rng, ordinal, step, variant)
                    gid = f"a5_e2_{ordinal:06d}"
                    g.update(quartet_id=gid, canonical_family_id=gid + "_instance",
                             partition=split, design_variant=variant)
                    for p in g["protocols"].values():
                        p.update(protocol_id=gid, family_id=g["canonical_family_id"], generator_seed=seed)
                    builder.verify_group(g)
                    keys = group_screen_keys(g, builder)
                    if keys & seen:
                        rejected += 1
                        continue
                    g["structure_screen_keys"] = sorted(keys)
                    groups[split].append(g)
                    seen.update(keys)
                    break
                else:
                    raise RuntimeError("Could not populate a stratum without graph overlaps; no silent fallback")
    return groups, {"candidate_groups_rejected_for_graph_overlap": rejected,
                    "pilot_screen_key_count": len(excluded), "global_screen_key_count": len(seen)}


def audit_partitions(groups, excluded, builder):
    owners, ids = {}, set()
    counts = {}
    for split in SPLITS:
        strata = Counter()
        for g in groups[split]:
            builder.verify_group(g)
            if g["quartet_id"] in ids or g["partition"] != split:
                raise ValueError("Duplicate group or incorrect partition")
            ids.add(g["quartet_id"])
            keys = group_screen_keys(g, builder)
            if keys != set(g["structure_screen_keys"]) or keys & excluded:
                raise ValueError("Structural metadata mismatch or pilot overlap")
            for key in keys:
                if key in owners:
                    raise ValueError("Graph copy reused across protocol instances: " + owners[key])
                owners[key] = g["quartet_id"]
            strata[(g["critical_step"], g["design_variant"])] += 1
        expected = len(groups[split]) // 24
        if len(strata) != 24 or set(strata.values()) != {expected}:
            raise ValueError("Position/terminal/rule-order design is not exactly balanced")
        counts[split] = {"quartets": len(groups[split]),
                         "position_counts": dict(Counter(g["critical_step"] for g in groups[split])),
                         "valid_terminal_end_quartets": sum(g["valid_end_is_terminal"] for g in groups[split]),
                         "strata": {f"step{k}_variant{v}": n for (k, v), n in sorted(strata.items())}}
    return {"status": "PASS", "unique_instances": len(ids), "splits": counts,
            "cross_split_and_pilot_graph_key_overlap": 0,
            "scope": "Whole-rule-graph nonisomorphism screening, not novel task motifs or historical training independence"}


def audit_arm(rows, n_groups, split, arm, builder, scorer):
    n = 4 * n_groups
    if len(rows) != n or len({r["trace_id"] for r in rows}) != n:
        raise ValueError("Incorrect row count or duplicate IDs")
    if len({r["messages"][1]["content"] for r in rows}) != n:
        raise ValueError("Duplicate model inputs")
    qs, pairs = defaultdict(list), defaultdict(list)
    for r in rows:
        qs[r["quartet_id"]].append(r); pairs[r["pair_id"]].append(r)
        if r["partition"] != split or r["condition"] != arm:
            raise ValueError("Misassigned row")
        if [m["role"] for m in r["messages"]] != ["system", "user", "assistant"]:
            raise ValueError("Unexpected messages layout")
        if (json.loads(r["messages"][2]["content"]) != r["label"]
                or not scorer.typed_schema(r["label"]) or scorer.consistency_errors(r["label"])):
            raise ValueError("Reference schema/consistency mismatch")
        if builder.reference_execute(r["protocol"], r["trace_events"]) != r["label"]:
            raise ValueError("Reference replay mismatch")
        if builder.render_independent(r["protocol"], r["trace_events"]) != r["messages"][1]["content"]:
            raise ValueError("Rendered input mismatch")
    if len(qs) != n_groups or len(pairs) != 2 * n_groups:
        raise ValueError("Incorrect grouping")
    for part in qs.values():
        cells = {(r["rule_condition"], r["history_condition"]): r for r in part}
        if len(part) != 4 or set(cells) != {(a, h) for a in ("A", "B") for h in ("h0", "h1")}:
            raise ValueError("Incomplete quartet")
        if any(r["label"]["is_valid"] is not ((a == "A") == (h == "h0")) for (a, h), r in cells.items()):
            raise ValueError("Four-cell truth table is not TFFT")
        if len({r["trace_events"][-1] for r in part}) != 1 or len({len(r["trace_events"]) for r in part}) != 1:
            raise ValueError("Unmatched final events or lengths")
        if len({r["canonical_family_id"] for r in part}) != 1:
            raise ValueError("Quartet split across instance IDs")
    for pair in pairs.values():
        if (len(pair) != 2 or {r["label"]["is_valid"] for r in pair} != {True, False}
                or len({r["rule_condition"] for r in pair}) != 1):
            raise ValueError("Pair is not one valid/one invalid under identical rules")
    return {"status": "PASS", "rows": n, "quartets": n_groups, "pairs": 2*n_groups,
            "valid": n//2, "invalid": n//2}


def build_arms(groups, system, builder, lookup, scorer):
    datasets, checks = {}, {}
    for split in SPLITS:
        history = builder.project_crosscheck(groups[split], system)
        for r in history:
            r.update(partition=split, condition="history", split="a5_e2_" + split)
        short = [lookup.make_lookup_row(r, builder) for r in history]
        for r in short:
            r.update(partition=split, condition="lookup", split="a5_e2_" + split)
        # Project interpreter independently handles empty legal prefixes here.
        lookup.project_crosscheck(short)
        for source, derived in zip(history, short):
            expected = lookup.make_lookup_row(source, builder)
            expected.update(partition=split, condition="lookup", split="a5_e2_" + split)
            if derived != expected or derived["canonical_family_id"] != source["canonical_family_id"]:
                raise ValueError("History/lookup derivation or cluster assignment changed")
        datasets[split] = {"history": history, "lookup": short}
        checks[split] = {a: audit_arm(rs, len(groups[split]), split, a, builder, scorer)
                         for a, rs in datasets[split].items()}
    return datasets, checks


def plan():
    return {"stage": "E2_data_split_frozen_only", "primary_task": "oracle_state_single_event_lookup",
            "secondary_task": "paired_full_history_transfer_and_side_effects",
            "discovery_initial_models": ["seed44", "seed46"],
            "primary_readout": "D_lookup from full true, minus false, candidate margins",
            "required_companions": ["B", "four_cell_accuracy", "strict_complete_output", "semantic_validity",
                                    "state_records", "joint", "FR", "FA", "unscored_outputs", "Boolean-token sensitivity"],
            "denominator": "All inputs; all four cells retained within each source instance, per checkpoint",
            "independent_unit": "New random protocol instance; no derivatives counted as independent instances",
            "generalization": "New whole-graph instances of the SAME generator/task motif; no novel-motif claim",
            "candidate_selection": "Discovery only, never confirmation or pilot scores",
            "confirmation_state": "RESERVED_NOT_FOR_INFERENCE_BEFORE_SELECTION_FREEZE",
            "confirmation_requirements": ["Freeze components, positions, directions and K after discovery",
                                           "Freeze matched random controls and full-generation conditions",
                                           "Freeze protocol-level uncertainty, primary comparisons and multiplicity plan"],
            "full_confirmatory_analysis_preregistered": False,
            "model_based_input_selection": False, "mechanistic_claim_supported_by_data_generation": False}


def publish(out, groups, datasets, checks, tokens, structural, source, builder, helper_hashes, seed, split_seed):
    statuses = [tokens[s][a]["status"] for s in SPLITS for a in ARMS]
    status = ("PREVIEW_ONLY_TOKENIZER_UNCHECKED" if all(x == "SKIP_PREVIEW_ONLY" for x in statuses)
              else "PASS_ALL_CHECKS" if all(x == "PASS" for x in statuses) else "NEEDS_REVIEW")
    files = {}
    def save_json(relative, obj):
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, obj)
        files[relative] = builder.sha256(path)
    save_json("protocol_groups.json", groups)
    save_json("source_binding.json", source)
    save_json("analysis_plan.json", plan())
    save_json("structure_audit.json", structural)
    split_map = []
    for s in SPLITS:
        for g in groups[s]:
            split_map.append({"canonical_family_id": g["canonical_family_id"], "source_quartet_id": g["quartet_id"],
                              "partition": s, "source_critical_step": g["critical_step"],
                              "design_variant": g["design_variant"]})
        for a in ARMS:
            folder = out / s / a
            folder.mkdir(parents=True, exist_ok=True)
            name = "inputs.jsonl" if status == "PASS_ALL_CHECKS" else "inputs_DRAFT.jsonl"
            path = folder / name
            with path.open("x", encoding="utf-8") as f:
                for r in datasets[s][a]:
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            rel = path.relative_to(out).as_posix()
            files[rel] = builder.sha256(path)
            save_json(f"{s}/{a}/tokenization.json", tokens[s][a])
            save_json(f"{s}/{a}/manifest.json", {"stage": "E2_new_protocol_instances",
                "partition": s, "condition": a, **checks[s][a], "status": status, "dataset_file": name,
                "dataset_sha256": files[rel], "input_budget": 1024, "generation_budget": 256,
                "model_inference_performed": False, "old_pilot_runner_compatible": False,
                "evaluation_role": "DISCOVERY_ONLY" if s == "discovery" else "RESERVED_UNTIL_SELECTION_FREEZE"})
    save_json("split_map.json", split_map)
    pairs = [{"partition": s, "source_trace_id": r["source_trace_id"], "lookup_trace_id": r["trace_id"],
              "source_quartet_id": r["source_quartet_id"], "canonical_family_id": r["canonical_family_id"]}
             for s in SPLITS for r in datasets[s]["lookup"]]
    save_json("history_lookup_pairs.json", pairs)
    # Only discovery examples are exported for immediate inspection.
    first = groups["discovery"][0]["quartet_id"]
    save_json("discovery_example.json", {a: [r for r in datasets["discovery"][a]
              if r.get("source_quartet_id", r["quartet_id"]) == first] for a in ARMS})
    design = {"stage": "E2_dataset_preparation", "status": status, "script_sha256": builder.sha256(__file__),
              "helper_hashes": helper_hashes, "generator_seed": seed, "split_seed": split_seed,
              "split_counts": {s: len(groups[s]) for s in SPLITS}, "structural_check": structural,
              "dataset_checks": checks, "files_sha256": files, "model_inference_performed": False,
              "base_weight_bytes_rehashed_this_stage": False,
              "claim_limits": ["Same branching/lookup motif as pilot, despite new whole-graph instances",
                               "Graph screen is conservative refinement, not full graph canonicalization",
                               "No guarantee of structural independence from historical training/test sets",
                               "Source position slices change graph/history; not isolated causal length effects",
                               "No model-based resampling, no query shortening based on scores",
                               "Confirmation inputs created but inference reserved until a later selection freeze",
                               "96/192 counts chosen for exact design balance and budget, not a power guarantee"]}
    write_json(out / "design.json", design)
    if status == "PASS_ALL_CHECKS":
        write_json(out / "DATA_READY.json", {"status": status, "design_sha256": builder.sha256(out / "design.json"),
                                             "discovery_inference_allowed_after_runner_validation": True,
                                             "confirmation_inference_allowed": False})
    return design


def summary(out, design, tokens):
    lines = ["=== E2 DATA PREPARATION SUMMARY ===", "status: " + design["status"]]
    for s in SPLITS:
        n = design["split_counts"][s]
        lines.append(f"{s}: {n} protocol quartets; history={n*4}, lookup={n*4}; valid/invalid per arm={n*2}/{n*2}")
        lines.append("  source positions: " + str(design["structural_check"]["splits"][s]["position_counts"]))
        for a in ARMS:
            t = tokens[s][a]
            lines.append(f"  {a}: tokenizer={t['status']} max_prompt={t.get('max_prompt_tokens', 'unchecked')} "
                         f"max_answer={t.get('max_reference_answer_tokens', 'unchecked')}")
            if t.get("failures"):
                lines.append("  first tokenizer failures: " + str(t["failures"][:2]))
    lines += ["All history/lookup derivatives remain in the same split: PASS",
              "Reference replay/project interpreter/labels: PASS",
              "Whole-graph overlap across pilot/discovery/confirmation: 0 after conservative screening",
              "Same generator motif; NOT a novel-motif or pure-length generalization claim.",
              "CPU data preparation only; no inference or component intervention.",
              "Confirmation reserved until selection/analysis freeze; old 96-row pilot runner is incompatible.",
              "Saved: " + str(out / "design.json")]
    return "\n".join(lines) + "\n"


def self_test(builder):
    original, _ = builder.build_groups(builder.SEED)
    excluded = set().union(*(group_screen_keys(g, builder) for g in original))
    groups, _ = generate_groups(builder, excluded, 24, 24, GENERATOR_SEED, SPLIT_SEED)
    result = audit_partitions(groups, excluded, builder)
    assert result["unique_instances"] == 48
    again, _ = generate_groups(builder, excluded, 24, 24, GENERATOR_SEED, SPLIT_SEED)
    assert groups == again
    p = deepcopy(groups["discovery"][0]["protocols"]["A"])
    old_keys = protocol_screen_keys(p, builder)
    smap = {s: "renamed_" + s for s in p["states"]}
    emap = {e: "renamed_" + e for e in p["events"]}
    p.update(states=[smap[s] for s in reversed(p["states"])],
             initial_state=smap[p["initial_state"]], terminal_states=[smap[s] for s in p["terminal_states"]],
             events=[emap[e] for e in reversed(p["events"])],
             transitions=[{"source": smap[t["source"]], "event": emap[t["event"]], "target": smap[t["target"]]}
                          for t in reversed(p["transitions"])])
    assert protocol_screen_keys(p, builder) == old_keys
    bad = deepcopy(groups)
    reused = deepcopy(bad["discovery"][0]); reused["partition"] = "confirmation"
    bad["confirmation"][0] = reused
    try:
        audit_partitions(bad, excluded, builder)
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-split reuse accepted")
    print("E2 self-tests: PASS (determinism, balanced splits, pilot exclusion, rename/order invariance, overlap rejection)", flush=True)
    return {"status": "PASS", "synthetic_groups": 48, "model_inference": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audit", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--discovery-groups", type=int, default=96)
    parser.add_argument("--confirmation-groups", type=int, default=192)
    parser.add_argument("--seed", type=int, default=GENERATOR_SEED)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--skip-tokenizer", action="store_true", help="Preview only, never DATA_READY")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    helpers = Path(__file__).resolve().parent
    builder = load_module("a5_e2_original_generator", helpers / BUILDER)
    tests = self_test(builder)
    if args.self_test:
        return 0
    if args.source_audit is None:
        parser.error("--source-audit is required")
    if min(args.seed, args.split_seed) < 0:
        parser.error("Seeds must be nonnegative")
    root = args.root.resolve()
    if not (root / "src/protocol_state_tracking").is_dir():
        raise ValueError("Project source directory not found")
    print("Checking completed E1c audit and frozen source identities ...", flush=True)
    source = check_sources(args.source_audit.resolve(), root, helpers, builder)
    lookup = load_module("a5_e2_original_lookup", helpers / LOOKUP)
    scorer = load_module("a5_e2_original_scorer", helpers / SCORER)
    sys.path.insert(0, str(root / "src"))
    parent = root / "outputs/a5_mechanistic"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="e2_data_", dir=str(parent)))
    print("Output directory:", out, flush=True)
    try:
        excluded = pilot_screen_keys(source["pilot_rows"], builder)
        print("Generating balanced new protocol instances and screening graph copies ...", flush=True)
        groups, sampling = generate_groups(builder, excluded, args.discovery_groups, args.confirmation_groups, args.seed, args.split_seed)
        structural = audit_partitions(groups, excluded, builder)
        structural.update(sampling)
        print("Crosschecking full-history and single-event labels with project interpreter ...", flush=True)
        datasets, checks = build_arms(groups, source["system"], builder, lookup, scorer)
        tokens = {}
        for split in SPLITS:
            tokens[split] = {}
            for arm in ARMS:
                print(f"Checking tokenizer on {split}/{arm}: {len(datasets[split][arm])} inputs (CPU only) ...", flush=True)
                tokens[split][arm] = ({"status": "SKIP_PREVIEW_ONLY"} if args.skip_tokenizer else
                    builder.tokenize_checks(datasets[split][arm], Path(source["configuration"]["model_path"]), 1024, 256))
        # Preserve exact identities through the end of this read-only source use.
        for path, digest in source["source_sha256"].items():
            if builder.sha256(path) != digest:
                raise ValueError("Source changed during data preparation: " + path)
        source.pop("pilot_rows")
        source["self_tests"] = tests
        design = publish(out, groups, datasets, checks, tokens, structural, source, builder,
                         {n: builder.sha256(helpers / n) for n in (BUILDER, LOOKUP, SCORER)}, args.seed, args.split_seed)
        text = summary(out, design, tokens)
        (out / "summary.txt").write_text(text, encoding="utf-8")
        print(text, flush=True)
        return 0 if design["status"] == "PASS_ALL_CHECKS" else 2
    except Exception as exc:
        write_json(out / "error.json", {"status": "ERROR", "error": str(exc), "traceback": traceback.format_exc()})
        print("Preparation stopped; no completed data marker. Inspect:", out / "error.json", flush=True)
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
