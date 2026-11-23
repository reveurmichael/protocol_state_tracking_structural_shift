"""Discovery-only baseline: seed44/46 x lookup/history, serial resumable jobs.

Uses the unchanged E0 runtime, E1 scoring/identity utilities and E2 data audits.
No training, hooks, adapter merge, confirmation inference or package changes.
All original records remain read-only. Each completed sample is atomic.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import fields
import hashlib
from importlib import metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HELPERS = ("A5_E1_run_pilot_v2.py", "A5_E0_3_runtime_check_v2.py",
           "A5_E0_2b_score_audit.py", "A5_E1_analyze_pilot.py",
           "A5_E2_prepare_data.py", "A5_E1_build_pilot.py", "A5_E1_build_lookup_control.py")
MODELS = ("seed44", "seed46")
ARMS = ("lookup", "history")
JOBS = tuple(m + "_" + a for m in MODELS for a in ARMS)
HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def dependencies():
    return SimpleNamespace(
        old=load("e2_baseline_e1", HELPERS[0]), runtime=load("e2_baseline_runtime", HELPERS[1]),
        scorer=load("e2_baseline_scorer", HELPERS[2]), audit=load("e2_baseline_audit", HELPERS[3]),
        prep=load("e2_baseline_prep", HELPERS[4]), builder=load("e2_baseline_builder", HELPERS[5]),
        lookup=load("e2_baseline_lookup", HELPERS[6]))


def check_bundle(data_dir, d):
    """Read discovery inputs only. Confirmation file contents are not opened."""
    old = d.old
    design_path = data_dir / "design.json"
    design = old.read_json(design_path)
    ready = old.read_json(data_dir / "DATA_READY.json")
    if (design.get("stage") != "E2_dataset_preparation" or design.get("status") != "PASS_ALL_CHECKS"
            or ready.get("status") != "PASS_ALL_CHECKS" or ready.get("design_sha256") != old.sha256(design_path)
            or ready.get("confirmation_inference_allowed") is not False):
        raise ValueError("Expected completed E2 data preparation with confirmation reserved")
    if old.sha256(HERE / HELPERS[4]) != design["script_sha256"]:
        raise ValueError("E2 preparation helper differs from frozen data")
    for name, digest in design["helper_hashes"].items():
        if Path(name).name != name or old.sha256(HERE / name) != digest:
            raise ValueError("Frozen data helper changed: " + name)
    bound = {}
    def read_bound(relative):
        path = data_dir / relative
        digest = design["files_sha256"].get(relative)
        if not digest or old.sha256(path) != digest:
            raise ValueError("Frozen data file changed: " + relative)
        bound[relative] = digest
        return path
    source = old.read_json(read_bound("source_binding.json"))
    plan = old.read_json(read_bound("analysis_plan.json"))
    if (plan.get("discovery_initial_models") != list(MODELS)
            or plan.get("confirmation_state") != "RESERVED_NOT_FOR_INFERENCE_BEFORE_SELECTION_FREEZE"):
        raise ValueError("Discovery model list or confirmation reservation differs")
    hashes = source["source_sha256"]
    for filename, expected in ((HELPERS[0], source["configuration"]["script_sha256"]),
                               (HELPERS[1], source["configuration"]["runtime_sha256"]),
                               (HELPERS[2], source["configuration"]["scorer_sha256"]),
                               (HELPERS[3], hashes.get(str((HERE / HELPERS[3]).resolve())))):
        if not expected or old.sha256(HERE / filename) != expected:
            raise ValueError("Runner/runtime/audit helper changed from E1: " + filename)
    datasets, manifests, token_reports = {}, {}, {}
    n = design["split_counts"]["discovery"]
    if type(n) is not int or n <= 0 or n % 24:
        raise ValueError("Discovery must retain complete balanced protocol groups")
    for arm in ARMS:
        folder = "discovery/" + arm + "/"
        manifest = old.read_json(read_bound(folder + "manifest.json"))
        dataset_path = read_bound(folder + "inputs.jsonl")
        tokens = old.read_json(read_bound(folder + "tokenization.json"))
        if (manifest.get("status") != "PASS_ALL_CHECKS" or manifest.get("partition") != "discovery"
                or manifest.get("condition") != arm or manifest.get("evaluation_role") != "DISCOVERY_ONLY"
                or manifest.get("dataset_sha256") != old.sha256(dataset_path)
                or manifest.get("input_budget") != 1024 or manifest.get("generation_budget") != 256
                or tokens.get("status") != "PASS"):
            raise ValueError("Discovery manifest/tokenizer contract failed: " + arm)
        rows = d.prep.read_rows(dataset_path)
        check = d.prep.audit_arm(rows, n, "discovery", arm, d.builder, d.scorer)
        if any(manifest.get(k) != check[k] for k in ("rows", "quartets", "pairs", "valid", "invalid")):
            raise ValueError("Discovery manifest counts disagree")
        details = tokens.get("details", [])
        if len(details) != len(rows) or {t["trace_id"] for t in details} != {r["trace_id"] for r in rows}:
            raise ValueError("Tokenizer detail coverage differs")
        for t in details:
            if (t.get("failures") or not 0 < t["prompt_tokens"] <= 1024
                    or not 0 < t["reference_answer_tokens"] <= 256
                    or t["candidate_suffix_ids"] != {"true,": [1866, 11], "false,": [3849, 11]}):
                raise ValueError("Frozen tokenizer details disagree with E0 boundary/budget")
        datasets[arm], manifests[arm], token_reports[arm] = rows, manifest, tokens
    sources = {r["trace_id"]: r for r in datasets["history"]}
    if {r["source_trace_id"] for r in datasets["lookup"]} != set(sources):
        raise ValueError("Lookup source coverage differs")
    for r in datasets["lookup"]:
        expected = d.lookup.make_lookup_row(sources[r["source_trace_id"]], d.builder)
        expected.update(partition="discovery", condition="lookup", split="a5_e2_discovery")
        if r != expected:
            raise ValueError("Lookup derivation/partition changed")
    return {"design": design, "source": source, "rows": datasets, "manifests": manifests,
            "tokens": token_reports, "bound_files": bound, "design_sha256": old.sha256(design_path),
            "ready_sha256": old.sha256(data_dir / "DATA_READY.json")}


def build_identity(args, bundle, d):
    # Reuse the exact E0-bound weight/package checks, then explicitly replace
    # pilot bookkeeping with the new discovery-only experiment identity.
    source = bundle["source"]
    for path, digest in source["source_sha256"].items():
        if d.old.sha256(path) != digest:
            raise ValueError("E1 provenance changed: " + path)
    manifest = dict(bundle["manifests"]["history"])
    manifest["e0_binding"] = source["pilot_manifest"]["e0_binding"]
    facade = SimpleNamespace(root=args.root, models=list(MODELS), pilot_dir=args.data_dir / "discovery/history")
    cfg = d.old.build_identity(facade, manifest, bundle["rows"]["history"])
    prior = source["configuration"]
    for model in MODELS:
        for field in ("weight_sha256", "config_sha256"):
            if cfg["adapters"][model][field] != prior["adapters"][model][field]:
                raise ValueError("Adapter differs from frozen pilot: " + model)
    for key in ("packages", "expected_attention_backend", "quantization", "generation_config", "small_model_files"):
        if d.old.stable(cfg[key]) != d.old.stable(prior[key]):
            raise ValueError("Runtime configuration differs from pilot: " + key)
    for name, item in cfg["base_weights"].items():
        if item["sha256"] != prior["base_weights"][name]["sha256"]:
            raise ValueError("Base weight differs from pilot")
    for k in ("pilot_dir", "pilot_sha256", "pilot_manifest_sha256"):
        cfg.pop(k)
    cfg.update(stage="E2_discovery_baseline", script_sha256=d.old.sha256(__file__),
               helper_hashes={f: d.old.sha256(HERE / f) for f in HELPERS}, data_dir=str(args.data_dir),
               data_design_sha256=bundle["design_sha256"], data_ready_sha256=bundle["ready_sha256"],
               discovery_files_sha256=bundle["bound_files"], jobs=list(JOBS), partition="discovery",
               confirmation_inference=False, arm_order=list(ARMS), max_log_interval=16,
               first_sample_repeat_check=True,
               score_policy={"strict_native": "Frozen audited schema, all-input denominators",
                             "semantic_native": "Unchanged E1 compatibility mapping; no repair",
                             "diagnostic": "Full true,/false, continuation; Boolean-token secondary",
                             "statistics": "Discovery description only; no confirmation or component selection",
                             "lookup_D": "Explicit state rule lookup; not inferred-history sensitivity"})
    return cfg


def validate_result(value, row, d):
    if value.get("trace_id") != row["trace_id"] or not isinstance(value.get("raw_prediction"), str):
        raise ValueError("Result trace ID/raw output mismatch")
    for k in ("logp_true", "logp_false", "margin", "seconds"):
        if type(value.get(k)) not in (int, float) or not math.isfinite(value[k]):
            raise ValueError("Missing/nonfinite result: " + k)
    if value["seconds"] < 0 or not math.isclose(value["margin"], value["logp_true"]-value["logp_false"], abs_tol=1e-6):
        raise ValueError("Invalid result duration or margin")
    ids = value.get("generated_ids")
    if (not isinstance(ids, list) or any(type(x) is not int or x < 0 for x in ids)
            or len(ids) != value.get("generated_token_count") or not 1 <= len(ids) <= 256
            or value.get("hit_max_new_tokens") is not (len(ids) >= 256)):
        raise ValueError("Generation metadata mismatch")
    parts = d.audit.token_parts(value)
    if not parts["available"]:
        raise ValueError("Missing verified candidate-token scores")


def saved_results(folder, rows, config_hash, model, arm, d):
    found = {}
    expected_names = {f"{i:04d}.json" for i in range(len(rows))}
    if (folder / "samples").exists():
        if {p.name for p in (folder / "samples").glob("*.json")} - expected_names:
            raise ValueError("Unexpected sample file; refusing mixed run")
    for i, row in enumerate(rows):
        path = folder / "samples" / f"{i:04d}.json"
        if not path.is_file():
            continue
        item = d.old.read_json(path)
        if any(item.get(k) != v for k, v in {
                "config_hash": config_hash, "model_id": model, "condition": arm, "partition": "discovery",
                "trace_id": row["trace_id"], "quartet_id": row["quartet_id"], "pair_id": row["pair_id"]}.items()):
            raise ValueError("Saved sample identity mismatch: " + str(path))
        validate_result(item["result"], row, d)
        found[row["trace_id"]] = item["result"]
    return found


def input_audit(prepared, rows, declared, tokenizer, d):
    detail = {r["trace_id"]: r for r in declared["details"]}
    audit = []
    if len(prepared) != len(rows):
        raise ValueError("Prepared coverage mismatch")
    for item, row in zip(prepared, rows):
        if item["trace_id"] != row["trace_id"] or item["messages"] != row["messages"][:-1]:
            raise ValueError("Labels/metadata entered the prompt or row ordering changed")
        decl = detail[row["trace_id"]]
        actual = {"trace_id": row["trace_id"], "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
                  "native_tokens": len(item["native_ids"]), "diagnostic_prefix_tokens": len(item["diagnostic_prefix_ids"]),
                  "candidate_suffix_ids": {k: v["suffix_ids"] for k, v in item["candidates"].items()}}
        if (actual["native_tokens"] != decl["prompt_tokens"]
                or actual["diagnostic_prefix_tokens"] != decl["diagnostic_prefix_tokens"]
                or actual["candidate_suffix_ids"] != decl["candidate_suffix_ids"]):
            raise ValueError("Executed tokenizer counts differ from data preparation")
        direct = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=False)
        if hasattr(direct, "keys"):
            direct = direct["input_ids"]
        if list(direct) != item["native_ids"]:
            raise ValueError("Direct template encoding differs")
        reference = tokenizer(row["messages"][-1]["content"] + tokenizer.eos_token,
                              add_special_tokens=False)["input_ids"]
        if len(reference) != decl["reference_answer_tokens"]:
            raise ValueError("Reference answer token count changed")
        audit.append(actual)
    return audit


def metrics(rows, results, arm, d):
    for row in rows:
        if row["trace_id"] not in results:
            raise ValueError("Incomplete input coverage")
        validate_result(results[row["trace_id"]], row, d)
    out = d.old.aggregate_results(rows, results, d.scorer)
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["quartet_id"]].append(row)
    boolean, strata = [], defaultdict(list)
    for q in out["quartets"]:
        group = by_group[q["quartet_id"]]
        margins = {r["rule_condition"]+"_"+r["history_condition"]:
                   d.audit.token_parts(results[r["trace_id"]])["boolean_token_margin"] for r in group}
        detail = d.audit.quartet_detail(margins)
        boolean.append(detail)
        step = group[0].get("source_critical_step", group[0]["critical_step"])
        q.update(source_critical_step=step, boolean_token_D=detail["D"], boolean_token_B=detail["B"],
                 boolean_token_all_four_correct=detail["diagnostic_all_four_correct"])
        strata[str(step)].append(q)
    out.update(partition="discovery", condition=arm, no_hooks=True,
               D_interpretation="explicit-state rule lookup" if arm == "lookup" else "rule/history contrast",
               boolean_token={"D_mean": statistics.mean(q["D"] for q in boolean),
                              "B_mean": statistics.mean(q["B"] for q in boolean),
                              "four_cell_accuracy": sum(q["diagnostic_all_four_correct"] for q in boolean)/len(boolean),
                              "full_boolean_sign_changes": sum(d.audit.token_parts(v)["full_vs_boolean_sign_disagree"] for v in results.values())},
               source_position_slices={k: {"quartets": len(qs), "D_mean": statistics.mean(q["D"] for q in qs),
                   "B_mean": statistics.mean(q["B"] for q in qs),
                   "four_cell_accuracy": sum(q["diagnostic_all_four_correct"] for q in qs)/len(qs)} for k, qs in strata.items()},
               scope="Discovery baseline only; source positions are descriptive, not isolated length effects")
    return out


def worker(args, d):
    saved = d.old.read_json(args.output_dir / "run_config.json")
    cfg, cfg_hash = saved["configuration"], saved["config_hash"]
    if (d.old.object_hash(cfg) != cfg_hash or cfg["script_sha256"] != d.old.sha256(__file__)
            or cfg.get("partition") != "discovery" or cfg.get("confirmation_inference") is not False
            or cfg.get("jobs") != list(JOBS) or args.worker not in JOBS):
        raise ValueError("Worker configuration mismatch")
    for name, digest in cfg["helper_hashes"].items():
        if d.old.sha256(HERE / name) != digest:
            raise ValueError("Worker helper changed: " + name)
    bundle = check_bundle(Path(cfg["data_dir"]), d)
    if bundle["design_sha256"] != cfg["data_design_sha256"] or bundle["bound_files"] != cfg["discovery_files_sha256"]:
        raise ValueError("Dataset differs from controller")
    model_id, arm = args.worker.split("_")
    rows = bundle["rows"][arm]
    folder = args.output_dir / model_id / arm
    folder.mkdir(parents=True, exist_ok=True)
    with d.old.process_lock(args.output_dir / "gpu_worker.lock"):
        completed = saved_results(folder, rows, cfg_hash, model_id, arm, d)
        if len(completed) == len(rows):
            m = metrics(rows, completed, arm, d)
            m.update(model_id=model_id, config_hash=cfg_hash)
            d.old.atomic_json(folder / "metrics.json", m)
            print(f"[{args.worker}] already complete; CPU scores reproduced", flush=True)
            return
        if {n: metadata.version(n) for n in cfg["packages"]} != cfg["packages"]:
            raise ValueError("Packages changed since E0")
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel, LoraConfig
        d.runtime.torch = torch
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        print(f"[{args.worker}] initializing CUDA ...", flush=True)
        d.old.atomic_json(folder / "cuda_check.json", d.old.initialize_cuda(torch))
        torch.manual_seed(0)
        path = Path(cfg["model_path"])
        for name, expected in cfg["base_weights"].items():
            stat = (path / name).stat()
            if stat.st_size != expected["bytes"] or stat.st_mtime_ns != expected["mtime_ns"]:
                raise ValueError("Base shard changed after preflight")
        for name, digest in cfg["small_model_files"].items():
            if d.old.sha256(path / name) != digest:
                raise ValueError("Small model/tokenizer file changed")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        inputs = [{"trace_id": r["trace_id"], "messages": r["messages"][:-1]} for r in rows]
        d.runtime.prepare_samples(tokenizer, inputs, cfg["max_length"])
        actual_inputs = input_audit(inputs, rows, bundle["tokens"][arm], tokenizer, d)
        audit_path = folder / "input_audit.json"
        if audit_path.exists() and d.old.read_json(audit_path) != actual_inputs:
            raise ValueError("Actual prompt tokens differ from saved run")
        d.old.atomic_json(audit_path, actual_inputs)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        print(f"[{args.worker}] loading 4-bit model; saved={len(completed)}/{len(rows)}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
            quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
        if getattr(model.config, "_attn_implementation", None) != cfg["expected_attention_backend"]:
            raise ValueError("Attention backend differs from E0")
        if d.old.stable(model.generation_config.to_dict()) != d.old.stable(cfg["generation_config"]):
            raise ValueError("Generation configuration differs from E0")
        adapter = cfg["adapters"][model_id]
        adapter_dir = Path(adapter["path"])
        for file, field in (("adapter_model.safetensors", "weight_sha256"), ("adapter_config.json", "config_sha256")):
            if d.old.sha256(adapter_dir / file) != adapter[field]:
                raise ValueError("Adapter changed: " + model_id)
        adapter_cfg = d.old.read_json(adapter_dir / "adapter_config.json")
        known = {f.name for f in fields(LoraConfig)}
        extra = {k: v for k, v in adapter_cfg.items() if k not in known}
        if any(not (v is None or v is False or v == {} or v == []) for v in extra.values()):
            raise ValueError("Unsupported active adapter options")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        state = d.runtime.adapter_status(model)
        if not state["all_enabled"] or not state["all_unmerged"]:
            raise ValueError("Adapter must be enabled and unmerged")
        model.eval(); model.config.use_cache = True
        device = model.get_input_embeddings().weight.device
        def evaluate(index):
            value = d.runtime.evaluate_sample(model, tokenizer, inputs[index], device, 256, probe=None)
            validate_result(value, rows[index], d)
            return value
        print(f"[{args.worker}] first-sample repeat/resume preflight ...", flush=True)
        first = evaluate(0)
        reference = completed.get(rows[0]["trace_id"])
        if reference is None:
            reference = evaluate(0)
        repeat = d.runtime.compare_runs({rows[0]["trace_id"]: reference}, {rows[0]["trace_id"]: first})
        d.old.atomic_json(folder / "repeat_check.json", repeat)
        if not repeat["pass"]:
            raise ValueError("Repeat/resume scores or generated tokens differ; results preserved")
        print(f"[{args.worker}] repeat/resume preflight PASS", flush=True)
        start = time.perf_counter()
        for i, row in enumerate(rows):
            tid = row["trace_id"]
            if tid in completed:
                continue
            value = first if i == 0 else evaluate(i)
            d.old.atomic_json(folder / "samples" / f"{i:04d}.json", {
                "model_id": model_id, "condition": arm, "partition": "discovery", "config_hash": cfg_hash,
                "trace_id": tid, "quartet_id": row["quartet_id"], "pair_id": row["pair_id"], "result": value})
            completed[tid] = value
            d.old.atomic_json(folder / "progress.json", {"job": args.worker, "completed": len(completed),
                "total": len(rows), "last_trace_id": tid, "latest_sample_seconds": value["seconds"],
                "new_worker_seconds": time.perf_counter()-start})
            if len(completed) == 1 or len(completed) % 16 == 0 or len(completed) == len(rows):
                print(f"[{args.worker}] {len(completed)}/{len(rows)} tokens={value['generated_token_count']} seconds={value['seconds']:.1f}", flush=True)
        d.old.atomic_json(folder / "runtime.json", {"model_id": model_id, "condition": arm, "config_hash": cfg_hash,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(0)/1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(0)/1024**3,
            "this_worker_seconds": time.perf_counter()-start, "unsupported_empty_adapter_fields": extra,
            "backend": cfg["expected_attention_backend"], "quantization_actual": quant.to_dict(),
            "generation_config": model.generation_config.to_dict(), "no_hooks": True,
            "note": "worker time after resume excludes old completed samples"})
        m = metrics(rows, completed, arm, d)
        m.update(model_id=model_id, config_hash=cfg_hash)
        d.old.atomic_json(folder / "metrics.json", m)
        print(f"[{args.worker}] COMPLETE", flush=True)


def pair_comparison(history, lookup, datasets):
    comparisons = {}
    for key in ("validity_correct", "records_correct", "joint_correct"):
        counts = {"both_correct": 0, "wrong_to_correct": 0, "correct_to_wrong": 0, "both_wrong": 0}
        for row in datasets["lookup"]:
            before = history["per_input_scoring"][row["source_trace_id"]]["semantic"][key]
            after = lookup["per_input_scoring"][row["trace_id"]]["semantic"][key]
            counts["both_correct" if before and after else "wrong_to_correct" if after else
                   "correct_to_wrong" if before else "both_wrong"] += 1
        comparisons[key] = {**counts, "count": len(datasets["lookup"]),
            "delta_pp": 100*(counts["wrong_to_correct"]-counts["correct_to_wrong"])/len(datasets["lookup"])}
    return {"history_to_lookup": comparisons,
            "scope": "Matched inputs with different history/output burdens; not a pure memory causal contrast"}


def publish_summary(out, bundle, cfg_hash, d):
    n_groups = len(bundle["rows"]["history"]) // 4
    lines = ["=== E2 DISCOVERY BASELINE SUMMARY ===", f"{n_groups}-quartet discovery only; no component intervention or confirmation inference.",
             "D/B are log-probability margins; accuracy rates below are percentages."]
    summaries = {}
    for job in JOBS:
        model, arm = job.split("_")
        path = out / model / arm / "metrics.json"
        if not path.is_file():
            lines.append(job + ": NOT_COMPLETED"); continue
        # Recompute from atomic samples; stale/hand-edited aggregate files cannot
        # silently become a completed experiment in the final summary.
        results = saved_results(path.parent, bundle["rows"][arm], cfg_hash, model, arm, d)
        if len(results) != len(bundle["rows"][arm]):
            lines.append(job + ": NOT_COMPLETED"); continue
        m = metrics(bundle["rows"][arm], results, arm, d)
        m.update(model_id=model, config_hash=cfg_hash)
        d.old.atomic_json(path, m)
        summaries[job] = m
        diag, sem, strict, boolean = m["diagnostic"], m["semantic_native"], m["strict_native"], m["boolean_token"]
        c = sem["counts"]
        lines.append(f"{job}: D={diag['D_mean']:.3f} B={diag['B_mean']:.3f} "
            f"Q4={diag['four_cell_accuracy']*100:.2f} StrictEM={strict['complete_output_accuracy_all']*100:.2f} "
            f"SemV={sem['validity_accuracy_all']*100:.2f} SemR={sem['state_record_accuracy_all']*100:.2f} SemJ={sem['joint_accuracy_all']*100:.2f}")
        lines.append(f"  FR={c['false_rejection']}/{strict['gold_valid_count']} FA={c['false_acceptance']}/{strict['gold_invalid_count']} "
            f"unscoredV={c['validity_unscored']} unusableR={c['records_unusable']} limitHits={m['generation_limit_hits']}")
        lines.append(f"  boolD={boolean['D_mean']:.3f} boolB={boolean['B_mean']:.3f} "
            f"signChanges={boolean['full_boolean_sign_changes']}/{len(bundle['rows'][arm])} mean_seconds={m['timing']['sample_seconds_mean']:.3f}")
    paired = {}
    for model in MODELS:
        if all(model+"_"+a in summaries for a in ARMS):
            p = pair_comparison(summaries[model+"_history"], summaries[model+"_lookup"], bundle["rows"])
            paired[model] = p
            v = p["history_to_lookup"]["validity_correct"]
            lines.append(f"{model} history->lookup: dSemV={v['delta_pp']:+.2f}pp W2C={v['wrong_to_correct']} C2W={v['correct_to_wrong']}")
    complete = len(summaries) == len(JOBS)
    lines += [f"Completed jobs: {len(summaries)}/{len(JOBS)}", "Confirmation inference: NOT RUN",
              "Lookup D measures explicit-state rule lookup. All results are discovery descriptions.",
              "Saved: " + str(out / "summary.json")]
    d.old.atomic_json(out / "summary.json", {"status": "COMPLETE_DISCOVERY_BASELINE" if complete else "INCOMPLETE",
        "config_hash": cfg_hash, "completed_jobs": list(summaries), "planned_jobs": list(JOBS),
        "jobs": summaries, "paired_history_lookup": paired, "confirmation_inference": False})
    text = "\n".join(lines)+"\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return complete


def save_configuration(out, cfg, d):
    cfg_hash = d.old.object_hash(cfg)
    path = out / "run_config.json"
    if path.exists():
        prior = d.old.read_json(path)
        if prior.get("config_hash") != cfg_hash or d.old.stable(prior.get("configuration")) != d.old.stable(cfg):
            raise ValueError("Different configuration in output directory; old results preserved, use a new directory")
    else:
        if any(p.name not in ("controller.lock", "controller_error.json") for p in out.iterdir()):
            raise ValueError("Refusing nonempty output directory without matching configuration")
        d.old.atomic_json(path, {"configuration": cfg, "config_hash": cfg_hash})
    return cfg_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--check-only", action="store_true", help="CPU identities/data checks, no GPU inference")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.data_dir, args.root = args.data_dir.resolve(), args.root.resolve()
    args.output_dir = (args.output_dir or args.data_dir.with_name(args.data_dir.name + "_baseline_v1")).resolve()
    if args.output_dir == args.data_dir or args.output_dir.is_relative_to(args.data_dir):
        raise ValueError("Output must be outside frozen dataset directory")
    d = dependencies()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        try:
            worker(args, d)
            return 0
        except Exception as exc:
            model, arm = args.worker.split("_")
            d.old.atomic_json(args.output_dir / model / arm / "error.json", {
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            print(f"[{args.worker}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            return 1
    try:
        with d.old.process_lock(args.output_dir / "controller.lock"):
            print("Checking frozen discovery inputs and helpers (CPU) ...", flush=True)
            bundle = check_bundle(args.data_dir, d)
            cfg = build_identity(args, bundle, d)
            cfg_hash = save_configuration(args.output_dir, cfg, d)
            print("Preflight PASS; discovery only. Output:", args.output_dir, flush=True)
            if args.check_only:
                print("CHECK_ONLY_COMPLETE: weights/configuration verified; no GPU inference.", flush=True)
                return 0
            for index, job in enumerate(JOBS, 1):
                print(f"=== Job {index}/{len(JOBS)}: {job} ===", flush=True)
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job,
                    "--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir), "--root", str(args.root)]
                code = subprocess.run(command, check=False).returncode
                if code:
                    publish_summary(args.output_dir, bundle, cfg_hash, d)
                    raise RuntimeError("Worker stopped: " + job + "; inspect its error.json. Saved samples preserved.")
            if not publish_summary(args.output_dir, bundle, cfg_hash, d):
                raise RuntimeError("Not all discovery jobs completed")
            print("E2_BASELINE_COMPLETE", flush=True)
    except Exception as exc:
        d.old.atomic_json(args.output_dir / "controller_error.json", {"error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()})
        print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
