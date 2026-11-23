"""CPU-only analysis of the COMPLETE frozen E2 confirmation experiment.

No model invocation, no selected-input analysis. Four primary contrasts use
the frozen paired protocol bootstrap and Bonferroni interval levels. Other
paired intervals are descriptive and cannot be promoted to primary tests.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from importlib import metadata
import importlib.util
import math
from pathlib import Path
import platform
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
RUNNER = "A5_E2_run_confirmation.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("confirmation_runner_analysis", HERE / RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bootstrap_counts(n, replicates, seed):
    import numpy as np
    if n < 2 or replicates < 100:
        raise ValueError("Insufficient bootstrap dimensions")
    rng = random.Random(seed)
    counts = np.zeros((replicates, n), dtype=np.int32)
    for b in range(replicates):
        for _ in range(n):
            counts[b, rng.randrange(n)] += 1
    return counts


def intervals(columns, ids, counts, primary=False):
    import numpy as np
    keys = list(columns)
    n = len(ids)
    if not keys or len(set(ids)) != n or counts.shape[1] != n or any(len(v) != n for v in columns.values()):
        raise ValueError("Incomplete or duplicate independent protocol effects")
    matrix = np.asarray([columns[k] for k in keys], dtype=np.float64).T
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite bootstrap effects")
    # This is the same Python RNG resampling and linear quantile calculation
    # as the frozen stdlib specification; the count matrix accelerates means.
    draws = (counts.astype(np.float64) @ matrix) / n
    levels = [.025, .975, .00625, .99375] if primary else [.025, .975]
    qs = np.quantile(draws, levels, axis=0, method="linear")
    result = {}
    for i, key in enumerate(keys):
        item = {"mean": statistics.mean(columns[key]), "interval_95": [float(qs[0, i]), float(qs[1, i])]}
        if primary:
            item["family_adjusted_interval_98_75"] = [float(qs[2, i]), float(qs[3, i])]
            item["adjusted_lower_bound_positive"] = bool(qs[2, i] > 0)
        result[key] = item
    return result


STRICT_METRICS = {
    "json_syntax_rate": "json_syntax_valid", "typed_schema_rate": "typed_schema_valid",
    "internal_consistency_rate": "internally_consistent", "validity_accuracy": "validity_correct",
    "record_accuracy": "records_correct", "strict_EM": "complete_correct",
    "record_right_judgment_wrong_rate": "correct_records_wrong_judgment",
    "record_right_judgment_missing_rate": "correct_records_missing_judgment"}


def protocol_vectors(rows, results, h):
    if set(results) != {r["trace_id"] for r in rows}:
        raise ValueError("Incomplete native-result denominator")
    groups = defaultdict(list)
    for row in rows:
        groups[row["canonical_family_id"]].append(row)
    vectors, detail = defaultdict(list), {}
    for family in sorted(groups):
        group = groups[family]
        if len(group) != 4 or len({r["quartet_id"] for r in group}) != 1:
            raise ValueError("One complete quartet per independent protocol required")
        if sum(r["label"]["is_valid"] for r in group) != 2:
            raise ValueError("Balanced quartet denominator required")
        strict = [h.d.scorer.score_one(r["label"], results[r["trace_id"]]["raw_prediction"]) for r in group]
        semantic = [h.d.old.semantic_fields(r, results[r["trace_id"]]["raw_prediction"], h.d.scorer) for r in group]
        margins = {r["rule_condition"] + "_" + r["history_condition"]: results[r["trace_id"]]["margin"] for r in group}
        boolean = {r["rule_condition"] + "_" + r["history_condition"]:
                   h.d.audit.token_parts(results[r["trace_id"]])["boolean_token_margin"] for r in group}
        full_detail, bool_detail = h.d.audit.quartet_detail(margins), h.d.audit.quartet_detail(boolean)
        value = {"D": full_detail["D"], "B": full_detail["B"], "Q4": float(full_detail["diagnostic_all_four_correct"]),
                 "Boolean_D": bool_detail["D"], "Boolean_B": bool_detail["B"],
                 "Boolean_Q4": float(bool_detail["diagnostic_all_four_correct"])}
        for key, field in STRICT_METRICS.items():
            value[key] = sum(s[field] for s in strict) / 4
        pairs = defaultdict(list)
        for r, s in zip(group, strict):
            pairs[r["pair_id"]].append(s)
        if len(pairs) != 2 or any(len(v) != 2 for v in pairs.values()):
            raise ValueError("Pair denominator mismatch")
        value["pair_complete_accuracy"] = sum(all(s["complete_correct"] for s in ss) for ss in pairs.values()) / 2
        value["invalid_step_accuracy"] = sum(s["invalid_step_correct"] for s in strict) / 2
        value["FR"] = sum(s["false_rejection"] for s in strict) / 2
        value["FA"] = sum(s["false_acceptance"] for s in strict) / 2
        value["unscored_valid_rate"] = sum(r["label"]["is_valid"] and s["unscored_validity"] for r, s in zip(group, strict)) / 2
        value["unscored_invalid_rate"] = sum(not r["label"]["is_valid"] and s["unscored_validity"] for r, s in zip(group, strict)) / 2
        for key, field in (("SemV", "validity_correct"), ("SemR", "records_correct"), ("SemJ", "joint_correct"),
                           ("semantic_unscored_rate", "validity_unscored"), ("unusable_records_rate", "records_unusable")):
            value[key] = sum(s[field] for s in semantic) / 4
        value["semantic_FR"] = sum(s["false_rejection"] for s in semantic) / 2
        value["semantic_FA"] = sum(s["false_acceptance"] for s in semantic) / 2
        value["generation_limit_rate"] = sum(results[r["trace_id"]]["hit_max_new_tokens"] for r in group) / 4
        for key, v in value.items():
            vectors[key].append(v)
        detail[family] = {"quartet_id": group[0]["quartet_id"],
            "source_step": group[0].get("source_critical_step", group[0]["critical_step"]), "metrics": value}
    return sorted(groups), dict(vectors), detail


def collect(run_dir, cfg, digest, plan, bundle, runner, h):
    old = h.d.old
    all_metrics, vectors, details, result_hashes = {}, {}, {}, {}
    ids = None
    for model in plan["models"]:
        done_path = run_dir / model / "confirmation_complete.json"
        done = old.read_json(done_path)
        if (done.get("config_hash") != digest or done.get("model_id") != model or done.get("status") != "COMPLETE"
                or done.get("samples") != 9216 or done.get("all_scalings_restored") is not True or done.get("adapter_unchanged") is not True):
            raise ValueError("Both full confirmation models must be complete")
        for path, sha in done["files_sha256"].items():
            if old.sha256(path) != sha:
                raise ValueError("Completed native result changed: " + path)
        result_hashes[str(done_path)] = old.sha256(done_path)
        all_metrics[model], vectors[model], details[model] = {}, {}, {}
        for arm in plan["arms"]:
            all_metrics[model][arm], vectors[model][arm], details[model][arm] = {}, {}, {}
            rows = bundle["rows"][arm]
            for condition in plan["conditions"]:
                name = condition["name"]
                folder = run_dir / model / arm / name
                ident = runner.identity(digest, model, arm, name)
                marker = old.read_json(folder / "complete.json")
                if marker != {"identity": ident, "rows": len(rows), "restoration_pass": True}:
                    raise ValueError("Condition completion/restoration mismatch")
                results = runner.saved_results(folder, rows, ident, h)
                m = runner.metrics(rows, results, h)
                if old.stable(m) != old.stable(old.read_json(folder / "metrics.json")):
                    raise ValueError("Saved metrics do not reproduce")
                group_ids, v, detail = protocol_vectors(rows, results, h)
                if ids is None:
                    ids = group_ids
                if ids != group_ids or len(ids) != 192:
                    raise ValueError("Protocol alignment differs between seeds/conditions/arms")
                if not math.isclose(statistics.mean(v["strict_EM"]), m["strict_native"]["complete_output_accuracy_all"], abs_tol=1e-12):
                    raise ValueError("Native protocol aggregation differs from frozen scorer")
                if not math.isclose(statistics.mean(v["D"]), m["diagnostic"]["D_mean"], abs_tol=1e-12):
                    raise ValueError("Diagnostic protocol aggregation differs")
                all_metrics[model][arm][name], vectors[model][arm][name], details[model][arm][name] = m, v, detail
            print(f"Reproduced {model}/{arm}: all 6 conditions, 768 inputs each", flush=True)
    return ids, all_metrics, vectors, details, result_hashes


def analyze(run_dir, runner, h):
    cfg, digest, plan = runner.bound_run(run_dir, h)
    if cfg["analysis_runtime"] != {"python": platform.python_version(), "numpy": metadata.version("numpy")}:
        raise ValueError("Analysis runtime differs from bound implementation")
    state = h.d.old.read_json(run_dir / "execution_status.json")
    if state.get("status") != "INFERENCE_COMPLETE" or state.get("config_hash") != digest:
        raise ValueError("Confirmation is not completely finished; no interim inference")
    bundle = runner.confirmation_bundle(run_dir, cfg, digest, plan, h)
    ids, metrics, vectors, details, hashes = collect(run_dir, cfg, digest, plan, bundle, runner, h)
    controls = [c["name"] for c in plan["conditions"] if c["name"].startswith("control_")]
    inputs = {m: {"clean": vectors[m]["lookup"]["clean"]["D"], "target_off": vectors[m]["lookup"]["target_off"]["D"],
                  "controls": [vectors[m]["lookup"][c]["D"] for c in controls]} for m in plan["models"]}
    primary_columns = h.freeze.contrast_columns(inputs, plan["models"])
    if set(primary_columns) != {c["id"] for c in plan["primary_analysis"]["contrasts"]}:
        raise ValueError("Primary family differs from frozen plan")
    bootstrap = plan["primary_analysis"]["bootstrap"]
    print("Computing frozen 20000-replicate paired protocol intervals ...", flush=True)
    counts = bootstrap_counts(len(ids), bootstrap["replicates"], bootstrap["seed"])
    primary = intervals(primary_columns, ids, counts, primary=True)
    secondary = {}
    for model in plan["models"]:
        secondary[model] = {}
        for arm in plan["arms"]:
            vs = vectors[model][arm]
            clean = vs["clean"]
            columns, units = {}, {}
            for name, vector in vs.items():
                if name == "clean":
                    continue
                for metric in clean:
                    is_score = metric in ("D", "B", "Boolean_D", "Boolean_B")
                    factor = 1. if is_score else 100.
                    key = name + "/" + metric
                    columns[key] = [(v - c) * factor for v, c in zip(vector[metric], clean[metric])]
                    units[key] = "log_probability_difference" if is_score else "percentage_points"
                columns[name + "/E"] = [c - v for c, v in zip(clean["D"], vector["D"])]
                columns[name + "/Boolean_E"] = [c - v for c, v in zip(clean["Boolean_D"], vector["Boolean_D"])]
                units[name + "/E"] = units[name + "/Boolean_E"] = "log_probability_difference"
            ci = intervals(columns, ids, counts)
            for k, v in ci.items():
                v.update(units=units[k], direction="clean_minus_intervention" if k.endswith(("/E", "/Boolean_E")) else "intervention_minus_clean",
                         scope="Descriptive secondary 95% interval; no multiplicity-adjusted claim")
            slices = {}
            for step in (2, 4, 8):
                positions = [i for i, family in enumerate(ids) if details[model][arm]["clean"][family]["source_step"] == step]
                slices[str(step)] = {"protocols": len(positions), "conditions": {
                    name: {key: statistics.mean(vals[i] for i in positions) for key, vals in vector.items()}
                    for name, vector in vs.items()}} if positions else {"protocols": 0}
            secondary[model][arm] = {"paired_differences": ci, "source_step_slices_descriptive": slices}
    report = {"status": "COMPLETE_FROZEN_CONFIRMATION_ANALYSIS", "config_hash": digest, "plan_hash": cfg["plan_hash"],
        "protocol_order": ids, "primary": primary, "secondary": secondary, "metrics": metrics,
        "protocol_details": details, "source_completion_hashes": hashes,
        "cross_seed_target_dependence_supported": all(primary[m + "_dependence"]["adjusted_lower_bound_positive"] for m in plan["models"]),
        "cross_seed_excess_over_fixed_controls_supported": all(primary[m + "_excess_over_controls"]["adjusted_lower_bound_positive"] for m in plan["models"]),
        "bootstrap": bootstrap, "limitations": plan["limitations"]}
    h.d.old.atomic_json(run_dir / "analysis.json", report)
    text = format_summary(report, plan)
    (run_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return report


def format_summary(report, plan):
    lines = ["=== E2 FROZEN CONFIRMATION SUMMARY ===", "plan_hash: " + report["plan_hash"],
             "Complete: 2 models x 2 arms x 6 conditions x 768 inputs.",
             "Primary: paired protocol means and Bonferroni-adjusted 98.75% percentile intervals."]
    for key, v in report["primary"].items():
        lo, hi = v["family_adjusted_interval_98_75"]
        lines.append(f"{key}: {v['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] lower>0={v['adjusted_lower_bound_positive']}")
    lines += ["Cross-seed dependence supported: " + str(report["cross_seed_target_dependence_supported"]),
              "Cross-seed excess over fixed controls supported: " + str(report["cross_seed_excess_over_fixed_controls_supported"]),
              "Native values below are percentages; FR/FA retain gold-valid/gold-invalid denominators.",
              "model arm condition D B Q4 StrictEM SemV SemR FR FA"]
    for model in plan["models"]:
        for arm in plan["arms"]:
            for condition in plan["conditions"]:
                name = condition["name"]
                m = report["metrics"][model][arm][name]
                dg, st, se = m["diagnostic"], m["strict_native"], m["semantic_native"]
                lines.append(f"{model} {arm} {name} {dg['D_mean']:.3f} {dg['B_mean']:.3f} "
                    f"{100*dg['four_cell_accuracy']:.2f} {100*st['complete_output_accuracy_all']:.2f} "
                    f"{100*se['validity_accuracy_all']:.2f} {100*se['state_record_accuracy_all']:.2f} "
                    f"{st['counts']['false_rejection']}/{st['gold_valid_count']} {st['counts']['false_acceptance']}/{st['gold_invalid_count']}")
    lines += ["Full diagnostics, malformed outputs, secondary paired intervals and source-step slices: analysis.json",
              "Scope: fixed checkpoints and three fixed controls; new instances of the same generator motif. No repair or full-circuit claim."]
    return "\n".join(lines) + "\n"


def self_test():
    runner = load_runner()
    h = runner.dependencies()
    ids = ["a", "b", "c", "d"]
    columns = {"seed44_dependence": [-1., 0., 3., 6.], "seed44_excess_over_controls": [-.5, 0., 1.5, 3.],
               "seed46_dependence": [-2., 0., 6., 12.], "seed46_excess_over_controls": [0., 1., 4., 7.]}
    counts = bootstrap_counts(4, 500, 55)
    fast = intervals(columns, ids, counts, primary=True)
    reference = h.freeze.paired_protocol_intervals(columns, ids, replicates=500, seed=55)
    for key in columns:
        for ci in ("interval_95", "family_adjusted_interval_98_75"):
            if any(abs(a-b) > 1e-10 for a,b in zip(fast[key][ci], reference[key][ci])):
                raise AssertionError("Accelerated bootstrap differs from frozen specification")
    try:
        intervals(columns, ["a", "a", "c", "d"], counts)
    except ValueError:
        pass
    else:
        raise AssertionError("Pseudoreplicated IDs accepted")
    print("Confirmation analysis self-tests: PASS (shared protocol resamples and intervals match frozen specification)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.run_dir is None:
        parser.error("--run-dir required")
    self_test()
    runner = load_runner()
    h = runner.dependencies()
    try:
        with h.d.old.process_lock(args.run_dir / "analysis.lock"):
            analyze(args.run_dir.resolve(), runner, h)
    except Exception as exc:
        h.d.old.atomic_json(args.run_dir / "analysis_error.json", {"error": str(exc)})
        print(f"Analysis stopped: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
