"""Freeze a confirmation analysis plan from completed discovery projections.

CPU only. Does not import torch, open confirmation inputs, or run inference.
Keeps the original data READY marker unchanged. A new confirmation runner
must bind its implementation and pass engineering checks before inference.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from importlib import metadata
import importlib.util
import math
from pathlib import Path
import random
import statistics
import sys
import traceback

HERE = Path(__file__).resolve().parent
PROJECTION = "A5_E2_scan_projections.py"
STAGE = "E2_confirmation_analysis_plan"
CONTROL_SEED = 2026111101
BOOTSTRAP_SEED = 2026111102
BOOTSTRAP_REPLICATES = 20000
CONTROL_COUNT = 3


def dependencies():
    spec = importlib.util.spec_from_file_location("confirmation_projection", HERE / PROJECTION)
    projection = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = projection
    spec.loader.exec_module(projection)
    fine, scan, base, d = projection.dependencies()
    return projection, fine, scan, base, d


def select_common_target(models, conditions, model_ids):
    """Require a common positive-E winner; do not silently invent a fallback."""
    winners, ranking = {}, {}
    for model in model_ids:
        values = models[model]["lookup"]
        if set(values) != set(conditions):
            raise ValueError("Target selection requires all scanned projections")
        for item in values.values():
            if any(type(item.get(k)) not in (int, float) or not math.isfinite(item[k])
                   for k in ("E", "delta_B", "boolean_E", "Q4_clean", "Q4_off")):
                raise ValueError("Nonfinite/missing discovery selection metric")
        ordered = sorted(conditions, key=lambda c: (-values[c]["E"], conditions[c]["layer"], conditions[c]["projection"]))
        if values[ordered[0]]["E"] <= 0:
            raise ValueError("No positive target effect; this shared-target plan does not apply")
        winners[model] = ordered[0]
        ranking[model] = [{"component": c, **conditions[c], **{k: values[c][k] for k in
            ("E", "delta_B", "boolean_E", "Q4_clean", "Q4_off")}} for c in ordered]
    if len(set(winners.values())) != 1:
        raise ValueError("The two models do not have a common top projection; no automatic alternative")
    name = next(iter(winners.values()))
    return {"component": name, **conditions[name], "per_model_winner": winners,
            "selection_rule": "Common top positive full-candidate lookup E projection across both discovery seeds",
            "tie_break": "Lower layer index then lexical projection name", "complete_rankings": ranking,
            "scope": "Only the projections in the discovery-selected layer union; not a whole-model ranking"}


def make_controls(target, fine_layers):
    pool = sorted(set(fine_layers) - {target["layer"]})
    if len(pool) < CONTROL_COUNT:
        raise ValueError("Insufficient fixed same-projection control pool")
    draw = random.Random(CONTROL_SEED).sample(pool, CONTROL_COUNT)
    return {"pool_layers_zero_based": pool, "projection": target["projection"],
            "random_seed": CONTROL_SEED, "sampling": "Python random.Random(seed).sample(sorted_pool, 3), without replacement",
            "draw_order": draw, "execution_order": sorted(draw),
            "components": [f"L{i:02d}_{target['projection']}" for i in sorted(draw)],
            "selection_uses_scores": False, "reroll_after_scores": False,
            "matching": "Same projection type, adapter rank and one-module intervention; within the scanned middle-layer band",
            "not_matched": ["Exact layer location", "Learned update norm", "Activation magnitude"],
            "claim_limit": "Comparison is conditional on these three fixed controls, not all model components or all random draws"}


def make_conditions(target, controls):
    conditions = [{"name": "clean", "targets": [], "scale_factor": 1.0},
                  {"name": "target_off", "targets": [{"layer": target["layer"], "projection": target["projection"]}], "scale_factor": 0.0},
                  {"name": "target_half", "targets": [{"layer": target["layer"], "projection": target["projection"]}], "scale_factor": 0.5}]
    conditions += [{"name": f"control_L{i:02d}_off", "targets": [{"layer": i, "projection": controls["projection"]}],
                    "scale_factor": 0.0} for i in controls["execution_order"]]
    for item in conditions:
        item.update(candidate_scoring=True, full_native_generation=True, positions="All token positions, including cached generation")
    return conditions


def contrast_columns(per_seed, model_ids):
    """One element per independent quartet; controls retained in paired order."""
    result = {}
    for model in model_ids:
        values = per_seed[model]
        clean, target = values["clean"], values["target_off"]
        controls = values["controls"]
        if len(controls) != CONTROL_COUNT or not clean or any(len(x) != len(clean) for x in [target] + controls):
            raise ValueError("Complete paired target/control quartets are required")
        if any(not math.isfinite(v) for xs in [clean, target] + controls for v in xs):
            raise ValueError("Nonfinite contrast data")
        effects = [c - t for c, t in zip(clean, target)]
        control_mean_effects = [statistics.mean(clean[i] - x[i] for x in controls) for i in range(len(clean))]
        result[model + "_dependence"] = effects
        result[model + "_excess_over_controls"] = [a - b for a, b in zip(effects, control_mean_effects)]
    return result


def percentile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def paired_protocol_intervals(columns, group_ids, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Percentile bootstrap with shared protocol resamples for all contrasts.

    These are approximate intervals for new protocols at fixed checkpoints
    and fixed controls, not uncertainty over training seeds or control draws.
    """
    n = len(group_ids)
    if n < 2 or len(set(group_ids)) != n or len(columns) != 4:
        raise ValueError("Require unique protocol IDs and the four primary contrasts")
    if replicates < 100 or any(len(v) != n or any(not math.isfinite(x) for x in v) for v in columns.values()):
        raise ValueError("Incomplete/nonfinite protocol effects or insufficient bootstrap draws")
    rng, draws = random.Random(seed), {k: [] for k in columns}
    for _ in range(replicates):
        indices = [rng.randrange(n) for _ in range(n)]
        for key, xs in columns.items():
            draws[key].append(statistics.mean(xs[i] for i in indices))
    alpha_each = 0.05 / 4
    result = {}
    for key, xs in columns.items():
        samples = sorted(draws[key])
        result[key] = {"mean": statistics.mean(xs), "interval_95": [percentile(samples, .025), percentile(samples, .975)],
                       "family_adjusted_interval_98_75": [percentile(samples, alpha_each / 2), percentile(samples, 1 - alpha_each / 2)]}
    return result


def read_projection(folder, projection, fine, scan, base, d):
    cfg, digest = projection.validate_configuration(d.old.read_json(folder / "run_config.json"), fine, scan, d)
    summary = d.old.read_json(folder / "summary.json")
    if (summary.get("stage") != projection.STAGE or summary.get("config_hash") != digest
            or summary.get("complete") is not True or set(summary.get("models", {})) != set(scan.MODELS)
            or summary.get("selection") != cfg["selection"] or summary.get("native_scan") is not False
            or summary.get("confirmation_inference") is not False):
        raise ValueError("Need both completed projection models, with unchanged discovery selection")
    bc, bundle, baselines, bh = scan.read_baseline(Path(cfg["baseline_dir"]), base, d)
    sources = dict(cfg["source_sha256"])
    sources.update(cfg["baseline_source_sha256"])
    sources.update(bh)
    def bind(path):
        sources[str(path)] = d.old.sha256(path)
    bind(folder / "run_config.json")
    bind(folder / "summary.json")
    bind(Path(cfg["baseline_dir"]) / "summary.json")
    fine_path = Path(cfg["fine_dir"]) / "run_config.json"
    fs = d.old.read_json(fine_path)
    if fs["config_hash"] != cfg["fine_config_hash"] or d.old.object_hash(fs["configuration"]) != fs["config_hash"]:
        raise ValueError("Individual-layer configuration mismatch")
    fine_layers = sorted({v[0] for v in fs["configuration"]["blocks_zero_based"].values()})
    bind(fine_path)
    models = {}
    for model in scan.MODELS:
        done_path = folder / model / "complete.json"
        done = d.old.read_json(done_path)
        if (done.get("config_hash") != digest or done.get("model_id") != model
                or done.get("adapter_file_unchanged") is not True or done.get("all_scalings_restored") is not True):
            raise ValueError("Missing projection completion/restoration")
        bind(done_path)
        models[model] = {}
        for arm in scan.ARMS:
            for suffix in ("_engineering.json", "_projection_engineering.json"):
                path = folder / model / (arm + suffix)
                if d.old.read_json(path).get("status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
                    raise ValueError("Projection engineering check is incomplete")
                bind(path)
            models[model][arm] = {}
            for name in cfg["conditions"]:
                target = folder / model / arm / name
                identity = {"config_hash": digest, "model_id": model, "arm": arm, "block": name, "scale": 0.0}
                values = scan.read_saved(target / "samples", bundle["rows"][arm], identity, d)
                reproduced = scan.aggregate(bundle["rows"][arm], baselines[model][arm], values, d)
                metrics = d.old.read_json(target / "metrics.json")
                if metrics.get("identity") != identity or metrics.get("restored_probe_pass") is not True:
                    raise ValueError("Condition identity/restoration missing")
                if any(d.old.stable(metrics.get(k)) != d.old.stable(v) for k, v in reproduced.items()):
                    raise ValueError("Projection condition metrics do not reproduce")
                if d.old.stable(summary["models"][model][arm][name]) != d.old.stable(reproduced):
                    raise ValueError("Projection summary does not reproduce")
                bind(target / "metrics.json")
                for path in sorted((target / "samples").glob("*.json")):
                    bind(path)
                models[model][arm][name] = reproduced
        print(f"Verified projection {model}: {len(cfg['conditions']) * len(scan.ARMS)} conditions; all inputs retained", flush=True)
    return cfg, bc, bundle, models, sources, fine_layers


def build_plan(folder, cfg, bc, bundle, models, sources, fine_layers, projection, fine, scan, base, d):
    target = select_common_target(models, cfg["conditions"], scan.MODELS)
    controls = make_controls(target, fine_layers)
    conditions = make_conditions(target, controls)
    design = bundle["design"]
    n = design["split_counts"]["confirmation"]
    if n != 192:
        raise ValueError("This confirmation budget/statistical plan requires the frozen 192 quartets")
    confirmation = {p: h for p, h in design["files_sha256"].items() if p.startswith("confirmation/")}
    expected_names = {f"confirmation/{a}/{name}" for a in scan.ARMS for name in ("inputs.jsonl", "manifest.json", "tokenization.json")}
    if set(confirmation) != expected_names or any(len(h) != 64 for h in confirmation.values()):
        raise ValueError("Frozen confirmation identities are incomplete")
    # Use already published hashes only: never hash/open reserved input contents.
    source_manifest = {"files_sha256": sources, "confirmation_contents_read": False}
    baseline_summary = d.old.read_json(Path(cfg["baseline_dir"]) / "summary.json")
    seconds = sum(baseline_summary["jobs"][m + "_" + a]["timing"]["sample_seconds_mean"]
                  for m in scan.MODELS for a in scan.ARMS)
    jobs = len(conditions) * len(scan.MODELS) * len(scan.ARMS)
    timings = 4 * n * len(conditions) * seconds
    helper_names = tuple(base.HELPERS) + (scan.BASELINE, fine.COARSE, projection.FINE, PROJECTION)
    primary = [{"id": m + "_" + c, "model": m, "arm": "lookup", "expected_direction": "positive"}
               for m in scan.MODELS for c in ("dependence", "excess_over_controls")]
    plan = {"stage": STAGE, "status": "PLAN_FROZEN_RUNNER_PENDING", "script_sha256": d.old.sha256(__file__),
        "helper_sha256": {f: d.old.sha256(HERE / f) for f in helper_names},
        "projection_run": str(folder), "projection_config_hash": d.old.object_hash(cfg),
        "source_manifest_hash": d.old.object_hash(source_manifest), "selection": target, "controls": controls,
        "conditions": conditions, "models": list(scan.MODELS), "arms": list(scan.ARMS),
        "data_dir": bc["data_dir"], "data_design_sha256": bundle["design_sha256"],
        "data_ready_sha256": bundle["ready_sha256"], "confirmation_files_expected_sha256": confirmation,
        "confirmation_file_content_hash_verified_this_stage": False, "confirmation_inputs_read": False,
        "confirmation_inference_performed": False, "runtime_reference": cfg["runtime_configuration"],
        "sample_design": {"quartets_per_arm": n, "inputs_per_arm": 4 * n, "valid_per_arm": 2 * n,
            "invalid_per_arm": 2 * n, "conditions_per_model_arm": len(conditions), "jobs": jobs,
            "planned_native_generations": jobs * 4 * n, "planned_candidate_pairs": jobs * 4 * n,
            "subsampling": False, "model_based_input_selection": False,
            "unit": "Canonical protocol instance: keep four cells, paired arms, all conditions and seeds together"},
        "primary_analysis": {"contrasts": primary,
            "dependence": "Per quartet D_clean - D_target_off; then average over 192 protocol instances",
            "excess_over_controls": "Per quartet (D_clean-D_target_off) minus mean of the three (D_clean-D_control_off)",
            "control_aggregation": "Equal-weight mean of the three fixed controls, never the least disruptive control",
            "no_pooling_seeds": True, "no_normalization_by_Dclean": True,
            "bootstrap": {"unit": "Protocol quartet", "method": "Paired unstratified percentile bootstrap, linear quantiles",
                "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                "group_order": "Sort canonical_family_id; require unique quartet per family and paired lookup/history mapping",
                "resampling": "One common index draw per replicate across all conditions, arms and checkpoints",
                "family_size": 4, "family_alpha": 0.05, "per_contrast_two_sided_level": 0.9875,
                "quantiles": [0.00625, 0.99375], "secondary_intervals": [0.025, 0.975],
                "multiplicity": "Bonferroni across four primary intervals; approximate bootstrap coverage, not finite-sample guarantee",
                "scope": "New same-generator protocols conditional on fixed checkpoints and fixed controls; not uncertainty across seeds or control draws"},
            "decision": "Assess each primary contrast using adjusted lower bound >0. Claim cross-seed dependence only if both dependence contrasts pass; stronger-than-fixed-controls only if both excess contrasts pass.",
            "otherwise": "Report effect estimates and uncertainty; no replacement target, new threshold, additional confirmatory samples or control redraw"},
        "secondary_analysis": {"metrics": ["D_clean and D_intervened", "B and delta_B", "Boolean-token D and E",
            "Diagnostic Q4", "JSON syntax", "typed schema", "internal consistency", "validity accuracy",
            "state-record accuracy", "first-invalid-step accuracy among gold invalid", "strict complete EM",
            "paired complete EM", "semantic compatibility scores", "FR/gold-valid", "FA/gold-invalid",
            "unscored valid and invalid outputs", "correct-record/wrong-judgment rate", "generation budget hits"],
            "native_scoring": "Unchanged E0 scorer.score_one/aggregate and E1 semantic_fields; no repairs or dropped malformed outputs",
            "native_differences": "Each intervention minus clean on aligned inputs; report absolute metrics, pp differences and protocol-paired 95% descriptive intervals",
            "dose": "Target scaling 1, 0.5, 0; intermediate direction descriptive, no post-hoc response-curve fitting",
            "history": "Matched secondary transfer/side-effect arm; low baseline limits interpretation",
            "subgroups": "Source step 2/4/8 descriptive only, not pure length effects",
            "multiplicity": "Secondary intervals are descriptive; do not promote a favorable endpoint to the primary test",
            "repair_claim": "This is a dependence experiment. Candidate E or reduced FR alone cannot establish improved state tracking."},
        "execution": {"model_order": list(scan.MODELS), "arm_order": list(scan.ARMS),
            "condition_order": [c["name"] for c in conditions], "row_order": "Frozen inputs.jsonl order",
            "generation": "Original greedy full task output; max_length=1024, max_new_tokens=256, no thinking",
            "engineering": ["Use fixed discovery-ID quartet, never select engineering inputs from confirmation",
                "Clean replay and source projection target parity on discovery",
                "Scaling 1 no-op; exact module addressing and exception-safe restoration",
                "Candidate-only parity with full scorer; generation cache behavior; restoration",
                "Engineering can diagnose numerical failures, not tune scientific selection"],
            "failures": "Stop on numerical, provenance or infrastructure failure; preserve samples and resume exact settings. Malformed model text is an observed outcome and remains scored.",
            "no_optional_stopping": "Finish every frozen condition. Incomplete runs reported incomplete, not used to adjust plan",
            "before_confirmation": "Bind tested runner/analyzer file hashes to this plan hash and write implementation receipt before opening confirmation inputs; verify reserved hashes only after that receipt",
            "no_original_marker_edit": True, "no_automatic_gpu_launch": True},
        "budget": {"seconds_extrapolated_from_clean_discovery_generation": timings,
            "hours_extrapolated": timings / 3600,
            "interpretation": "Planning estimate only: clean discovery mean seconds times confirmation workload; excludes engineering and possible intervention length changes"},
        "limitations": ["Exploratory target selection completed before confirmation inference; not an externally registered preregistration",
            "Selection includes only discovery-selected layers/projections, not exhaustive whole-model search",
            "New protocol instances of same generator motif; no novel-motif or pure-length generalization claim",
            "Two checkpoints selected for known behavior; not a training-seed population estimate",
            "Controls match projection type/rank/module count and layer band, not exact position/update norm/activation scale",
            "Three control draws do not characterize the full random-control distribution",
            "LoRA module intervention is not head ablation; all-position effects do not localize computation in time",
            "No full-circuit, uniqueness, necessary-in-all-contexts or functional-specificity claim"]}
    return plan, source_manifest


def save_plan(out, plan, sources, d):
    out.mkdir(parents=True, exist_ok=True)
    digest = d.old.object_hash(plan)
    manifest_path, plan_path = out / "source_manifest.json", out / "plan.json"
    if manifest_path.exists():
        if d.old.read_json(manifest_path) != sources:
            raise ValueError("Existing source manifest differs; frozen files preserved")
    else:
        d.old.atomic_json(manifest_path, sources)
    if plan_path.exists():
        prior = d.old.read_json(plan_path)
        if prior.get("plan_hash") != digest or prior.get("plan") != plan:
            raise ValueError("Existing plan differs; no overwrite or automatic re-freeze")
    else:
        d.old.atomic_json(plan_path, {"plan_hash": digest, "plan": plan,
            "created_at_utc": datetime.now(timezone.utc).isoformat()})
    return digest


def summary(plan, digest, out):
    design = plan["sample_design"]
    lines = ["=== E2 CONFIRMATION PLAN FREEZE ===", "status: PLAN_FROZEN_RUNNER_PENDING",
        "target: " + plan["selection"]["component"], "layer indices: ZERO-BASED",
        "fixed controls: " + ", ".join(plan["controls"]["components"]),
        "conditions: " + ", ".join(c["name"] for c in plan["conditions"]),
        "models: " + ", ".join(plan["models"]), "arms: lookup, history",
        f"confirmation per arm: {design['quartets_per_arm']} quartets / {design['inputs_per_arm']} inputs",
        f"full native + candidate scoring: {design['jobs']} jobs / {design['planned_native_generations']} generated outputs",
        "primary: target E and target E minus mean control E, separately for each seed",
        "statistics: four primary contrasts, protocol-paired bootstrap; adjusted 98.75% intervals",
        f"rough generation budget from discovery: {plan['budget']['hours_extrapolated']:.1f} hours; not a runtime guarantee",
        "confirmation contents opened: NO; GPU/model inference: NO; original data markers unchanged",
        "Next: bind and validate confirmation runner/analyzer against this plan before inference.",
        "plan_hash: " + digest, "Saved: " + str(out / "plan.json")]
    return "\n".join(lines) + "\n"


def self_test():
    conditions = {f"L{i:02d}_{p}": {"layer": i, "projection": p} for i in (13, 18, 21) for p in ("q_proj", "k_proj", "v_proj", "o_proj")}
    rows = [[-.015, -.072, .090, .571, .033, .049, .141, .957, .289, .069, .276, .475],
            [.076, .003, .266, .851, .015, -.003, .203, .907, .160, .061, .169, .237]]
    models = {m: {"lookup": {c: {"E": v, "delta_B": 0., "boolean_E": v, "Q4_clean": .5, "Q4_off": .5}
               for c, v in zip(conditions, vals)}} for m, vals in zip(("seed44", "seed46"), rows)}
    target = select_common_target(models, conditions, ("seed44", "seed46"))
    assert target["component"] == "L18_o_proj"
    controls = make_controls(target, list(range(12, 24)))
    assert controls["draw_order"] == [16, 12, 15] and controls["execution_order"] == [12, 15, 16]
    assert controls == make_controls(target, list(reversed(range(12, 24))))
    assert len(make_conditions(target, controls)) == 6
    models["seed46"]["lookup"]["L13_o_proj"]["E"] = 2.
    try:
        select_common_target(models, conditions, ("seed44", "seed46"))
    except ValueError:
        pass
    else:
        raise AssertionError("Disagreeing winner accepted")
    data = {m: {"clean": [5., 5., 5.], "target_off": [3., 3., 3.],
                "controls": [[4., 4., 4.], [4., 4., 4.], [4., 4., 4.]]} for m in ("seed44", "seed46")}
    contrasts = contrast_columns(data, ("seed44", "seed46"))
    assert contrasts["seed44_dependence"] == [2.] * 3
    assert contrasts["seed44_excess_over_controls"] == [1.] * 3
    intervals = paired_protocol_intervals(contrasts, ["a", "b", "c"], replicates=100)
    assert intervals["seed46_dependence"]["family_adjusted_interval_98_75"] == [2., 2.]
    assert intervals["seed44_excess_over_controls"]["mean"] == 1.
    try:
        paired_protocol_intervals(contrasts, ["a", "a", "c"], replicates=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Pseudoreplicated protocol IDs accepted")
    data["seed44"]["controls"][0].pop()
    try:
        contrast_columns(data, ("seed44", "seed46"))
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete pairs accepted")
    assert percentile([0., 10.], .25) == 2.5
    print("Freeze self-tests: PASS (common winner, deterministic controls, contrast direction, fixed control mean, paired intervals and incomplete-data rejection)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.projection_dir is None:
        parser.error("--projection-dir is required")
    self_test()
    folder = args.projection_dir.resolve()
    out = (args.output_dir or folder.with_name(folder.name + "_confirm_plan_v1")).resolve()
    projection, fine, scan, base, d = dependencies()
    if out == folder or out.is_relative_to(folder):
        raise ValueError("Plan directory must be outside frozen projection results")
    try:
        out.mkdir(parents=True, exist_ok=True)
        with d.old.process_lock(out / "freeze.lock"):
            print("Auditing completed discovery projections; confirmation contents remain unopened ...", flush=True)
            cfg, bc, bundle, models, sources, fine_layers = read_projection(folder, projection, fine, scan, base, d)
            for original in (Path(bc["data_dir"]), Path(cfg["baseline_dir"]), Path(cfg["fine_dir"])):
                if out == original or out.is_relative_to(original):
                    raise ValueError("Plan directory overlaps a frozen source")
            plan, sources = build_plan(folder, cfg, bc, bundle, models, sources, fine_layers, projection, fine, scan, base, d)
            digest = save_plan(out, plan, sources, d)
            text = summary(plan, digest, out)
            summary_path = out / "summary.txt"
            if summary_path.exists() and summary_path.read_text(encoding="utf-8") != text:
                raise ValueError("Existing frozen summary differs")
            if not summary_path.exists():
                summary_path.write_text(text, encoding="utf-8")
            print(text, flush=True)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
