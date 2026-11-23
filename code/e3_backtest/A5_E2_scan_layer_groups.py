"""Discovery-only coarse LoRA ablation, six fixed groups of six Qwen layers.

Vanilla unmerged q/k/v/o LoRA only. Set selected module.scaling to zero,
restore in finally; no weights changed/saved, no attention-head hooks.
PEFT 0.18.1 implementation checked at:
https://raw.githubusercontent.com/huggingface/peft/v0.18.1/src/peft/tuners/lora/bnb.py
Candidate-only scan; small full-generation engineering controls are separate.
Keep all frozen A5 helpers beside this script. Confirmation is never read.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields
from importlib import metadata
import importlib.util
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BASELINE = "A5_E2_run_baseline.py"
MODELS = ("seed44", "seed46")
ARMS = ("lookup", "history")
BLOCKS = {f"L{start:02d}_{start+5:02d}": list(range(start, start+6)) for start in range(0, 36, 6)}


def dependencies():
    spec = importlib.util.spec_from_file_location("layer_scan_baseline", HERE / BASELINE)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    return base, base.dependencies()


def inventory(model):
    core = model.get_base_model()
    if core.config.num_hidden_layers != 36 or len(core.model.layers) != 36:
        raise ValueError("This frozen coarse plan requires 36 layers")
    entries, seen = [], set()
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A"):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$", name)
        if not match:
            raise ValueError("Unexpected adapter module: " + name)
        layer, proj = int(match[1]), match[2]
        if (layer, proj) in seen or not 0 <= layer < 36:
            raise ValueError("Duplicate/invalid adapter layer")
        seen.add((layer, proj))
        active = list(module.active_adapters)
        if (len(active) != 1 or set(module.lora_A) != set(active) or set(module.lora_B) != set(active)
                or module.disable_adapters or module.merged_adapters or module.training):
            raise ValueError("Expected one enabled, unmerged, eval-mode adapter")
        key = active[0]
        if (getattr(module, "lora_variant", {}) or any(getattr(module, "use_dora", {}).values())
                or any(getattr(module, "lora_bias", {}).values())):
            raise ValueError("Nonvanilla LoRA cannot use this intervention")
        scale = module.scaling[key]
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid original LoRA scaling")
        entries.append({"name": name, "layer": layer, "projection": proj, "adapter": key,
                        "original_scale": scale, "module": module})
    if seen != {(i, p) for i in range(36) for p in ("q_proj", "k_proj", "v_proj", "o_proj")}:
        raise ValueError("Expected exactly 144 q/k/v/o adapter modules")
    return entries


def assert_scales(entries, selected=(), factor=1.0):
    selected = set(selected)
    for e in entries:
        expected = e["original_scale"] * (factor if e["layer"] in selected else 1.0)
        if e["module"].scaling[e["adapter"]] != expected:
            raise RuntimeError("Unexpected scaling state: " + e["name"])


@contextmanager
def scaled(entries, layers, factor):
    layers = set(layers)
    if not layers or not layers <= set(range(36)) or factor not in (0.0, 0.5, 1.0):
        raise ValueError("Invalid scaling intervention")
    assert_scales(entries)
    try:
        for e in entries:
            if e["layer"] in layers:
                e["module"].scaling[e["adapter"]] = e["original_scale"] * factor
        assert_scales(entries, layers, factor)
        yield
        assert_scales(entries, layers, factor)
    finally:
        for e in entries:
            e["module"].scaling[e["adapter"]] = e["original_scale"]
        assert_scales(entries)


def score_candidates(model, item, device, torch):
    # Same teacher-forced positions and float32 log-softmax as E0 runtime;
    # validated against saved E2 candidate scores before any scan is permitted.
    start = time.perf_counter()
    scores = {}
    for text in ("true,", "false,"):
        c = item["candidates"][text]
        ids = torch.tensor([c["all_ids"]], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
            p, n = len(item["diagnostic_prefix_ids"]), len(c["suffix_ids"])
            logits = output.logits[0, p-1:p+n-1, :].float()
            targets = torch.tensor(c["suffix_ids"], dtype=torch.long, device=logits.device)
            values = logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
            if values.numel() != n or not torch.isfinite(values).all().item():
                raise RuntimeError("Missing/nonfinite candidate scores")
            scores[text] = {"token_ids": c["suffix_ids"], "token_logps": values.cpu().tolist(),
                            "sum_logp": float(values.sum().item())}
            del output, logits, values
    t, f = scores["true,"]["sum_logp"], scores["false,"]["sum_logp"]
    return {"trace_id": item["trace_id"], "logp_true": t, "logp_false": f, "margin": t-f,
            "candidate_details": scores, "seconds": time.perf_counter()-start}


def validate_score(value, tid, d):
    if value.get("trace_id") != tid:
        raise ValueError("Score trace mismatch")
    if any(type(value.get(k)) not in (int, float) or not math.isfinite(value[k])
           for k in ("logp_true", "logp_false", "margin", "seconds")):
        raise ValueError("Nonfinite/missing score")
    if not math.isclose(value["margin"], value["logp_true"]-value["logp_false"], abs_tol=1e-6):
        raise ValueError("Score margin mismatch")
    if value["seconds"] < 0 or not d.audit.token_parts(value)["available"]:
        raise ValueError("Missing candidate details")


def scores_equal(a, b, d):
    validate_score(b, a["trace_id"], d)
    keys = ("logp_true", "logp_false", "margin")
    if not all(math.isclose(a[k], b[k], abs_tol=d.runtime.ATOL, rel_tol=d.runtime.RTOL) for k in keys):
        return False
    return all(math.isclose(x, y, abs_tol=d.runtime.ATOL, rel_tol=d.runtime.RTOL)
        for key in ("true,", "false,") for x, y in zip(a["candidate_details"][key]["token_logps"],
                                                       b["candidate_details"][key]["token_logps"]))


def read_baseline(folder, base, d):
    saved = d.old.read_json(folder / "run_config.json")
    cfg, digest = saved["configuration"], saved["config_hash"]
    if (d.old.object_hash(cfg) != digest or cfg.get("stage") != "E2_discovery_baseline"
            or cfg.get("partition") != "discovery" or cfg.get("confirmation_inference") is not False
            or cfg["script_sha256"] != d.old.sha256(HERE / BASELINE)):
        raise ValueError("Invalid frozen baseline configuration/helper")
    for name, h in cfg["helper_hashes"].items():
        if Path(name).name != name or d.old.sha256(HERE / name) != h:
            raise ValueError("Baseline helper changed: " + name)
    bundle = base.check_bundle(Path(cfg["data_dir"]), d)
    if bundle["design_sha256"] != cfg["data_design_sha256"] or bundle["bound_files"] != cfg["discovery_files_sha256"]:
        raise ValueError("Discovery data changed")
    summary = d.old.read_json(folder / "summary.json")
    if (summary.get("status") != "COMPLETE_DISCOVERY_BASELINE" or summary.get("config_hash") != digest
            or set(summary.get("completed_jobs", [])) != set(base.JOBS)):
        raise ValueError("All four baseline jobs must be complete")
    results, hashes = {}, {str(folder / "run_config.json"): d.old.sha256(folder / "run_config.json")}
    for m in MODELS:
        results[m] = {}
        for arm in ARMS:
            job = folder / m / arm
            rows = bundle["rows"][arm]
            values = base.saved_results(job, rows, digest, m, arm, d)
            reproduced = base.metrics(rows, values, arm, d)
            old = summary["jobs"][m+"_"+arm]
            for key in ("diagnostic", "strict_native", "semantic_native", "boolean_token"):
                if d.old.stable(reproduced[key]) != d.old.stable(old[key]):
                    raise ValueError("Baseline scores do not reproduce: " + m+"/"+arm+"/"+key)
            results[m][arm] = values
            for path in [job / "input_audit.json"] + sorted((job / "samples").glob("*.json")):
                hashes[str(path)] = d.old.sha256(path)
    return cfg, bundle, results, hashes


def scan_identity(args, baseline_cfg, bundle, baseline_hashes, base, d):
    fresh = base.build_identity(SimpleNamespace(root=args.root, data_dir=Path(baseline_cfg["data_dir"])), bundle, d)
    # Re-hash weights; a content-preserving timestamp change is not a new model.
    for key in ("packages", "model_path", "small_model_files", "adapters", "expected_attention_backend",
                "quantization", "generation_config", "helper_hashes"):
        if d.old.stable(fresh[key]) != d.old.stable(baseline_cfg[key]):
            raise ValueError("Runtime changed since baseline: " + key)
    for name, item in fresh["base_weights"].items():
        if item["sha256"] != baseline_cfg["base_weights"][name]["sha256"]:
            raise ValueError("Base content changed")
    return {"stage": "E2_discovery_coarse_layer_scan", "script_sha256": d.old.sha256(__file__),
            "baseline_helper_sha256": d.old.sha256(HERE / BASELINE), "baseline_dir": str(args.baseline_dir),
            "baseline_source_sha256": baseline_hashes, "runtime_configuration": fresh,
            "blocks_zero_based": BLOCKS, "models": list(MODELS), "arms": list(ARMS),
            "scale_factor": 0.0, "intervention": "q/k/v/o LoRA scaling only; selected layers, every input position",
            "primary": "lookup E = D_clean - D_off (positive indicates dependence)",
            "secondary": "delta_B = B_off - B_clean, Boolean token, Q4, history transfer",
            "native_generation": "Engineering quartet only; NO full-scan native accuracy claim",
            "selection": "Fixed six disjoint blocks; no automatic top-head or confirmation selection",
            "confirmation_inference": False, "candidate_failure_policy": "Stop and preserve; never omit failed cells"}


def aggregate(rows, clean, off, d):
    expected = {r["trace_id"] for r in rows}
    if set(clean) != expected or set(off) != expected:
        raise ValueError("Incomplete scan; all inputs remain required")
    groups = defaultdict(list)
    for row in rows:
        validate_score(off[row["trace_id"]], row["trace_id"], d)
        groups[row["quartet_id"]].append(row)
    quartets = []
    for gid, group in groups.items():
        details = {}
        for label, values in (("clean", clean), ("off", off)):
            details[label] = d.audit.quartet_detail({r["rule_condition"]+"_"+r["history_condition"]:
                                                    values[r["trace_id"]]["margin"] for r in group})
            details[label+"_boolean"] = d.audit.quartet_detail({r["rule_condition"]+"_"+r["history_condition"]:
                d.audit.token_parts(values[r["trace_id"]])["boolean_token_margin"] for r in group})
        a, b = details["clean"], details["off"]
        quartets.append({"quartet_id": gid, "canonical_family_id": group[0]["canonical_family_id"],
            "source_critical_step": group[0].get("source_critical_step", group[0]["critical_step"]),
            **details, "E": a["D"]-b["D"], "delta_B": b["B"]-a["B"],
            "boolean_E": details["clean_boolean"]["D"]-details["off_boolean"]["D"],
            "boolean_delta_B": details["off_boolean"]["B"]-details["clean_boolean"]["B"]})
    n = len(quartets)
    return {"rows": len(rows), "quartets_count": n,
            "D_clean": statistics.mean(q["clean"]["D"] for q in quartets),
            "D_off": statistics.mean(q["off"]["D"] for q in quartets),
            "E": statistics.mean(q["E"] for q in quartets),
            "delta_B": statistics.mean(q["delta_B"] for q in quartets),
            "positive_E_quartets": sum(q["E"] > 0 for q in quartets),
            "negative_E_quartets": sum(q["E"] < 0 for q in quartets),
            "Q4_clean": sum(q["clean"]["diagnostic_all_four_correct"] for q in quartets)/n,
            "Q4_off": sum(q["off"]["diagnostic_all_four_correct"] for q in quartets)/n,
            "boolean_E": statistics.mean(q["boolean_E"] for q in quartets),
            "boolean_delta_B": statistics.mean(q["boolean_delta_B"] for q in quartets),
            "quartets": quartets, "native_generation_evaluated": False,
            "statistics": "Discovery descriptive effects only; no p-values or selected-head conclusions"}


def read_saved(folder, rows, identity, d):
    results = {}
    expected_names = {f"{i:04d}.json" for i in range(len(rows))}
    if folder.exists() and {p.name for p in folder.glob("*.json")} - expected_names:
        raise ValueError("Unexpected scan sample files")
    for i, row in enumerate(rows):
        path = folder / f"{i:04d}.json"
        if path.exists():
            saved = d.old.read_json(path)
            if saved.get("identity") != identity or saved.get("trace_id") != row["trace_id"]:
                raise ValueError("Scan sample identity mismatch")
            validate_score(saved["result"], row["trace_id"], d)
            results[row["trace_id"]] = saved["result"]
    return results


def engineering(model, tokenizer, prepared, rows, baseline, entries, device, base, d, torch, out):
    # Fixed by source ID, not by correctness or intervention effect.
    first_group = min(r["quartet_id"] for r in rows)
    indices = [i for i, row in enumerate(rows) if row["quartet_id"] == first_group]
    if len(indices) != 4:
        raise ValueError("Engineering test requires one whole quartet")
    report = {"scope": "One ID-selected discovery quartet for this task; not scientific sample selection",
              "trace_ids": [rows[i]["trace_id"] for i in indices], "status": "INCOMPLETE", "conditions": {}}
    def run(name):
        values = {}
        for i in indices:
            value = d.runtime.evaluate_sample(model, tokenizer, prepared[i], device, 256, probe=None)
            base.validate_result(value, rows[i], d)
            candidate = score_candidates(model, prepared[i], device, torch)
            if not scores_equal(value, candidate, d):
                raise ValueError("Candidate-only scorer differs from E0 complete scorer")
            values[rows[i]["trace_id"]] = value
        report["conditions"][name] = values
        d.old.atomic_json(out, report)
        return values
    def equal(label, a, b):
        comparison = d.runtime.compare_runs(a, b)
        report[label] = comparison
        d.old.atomic_json(out, report)
        if not comparison["pass"]:
            raise ValueError("Engineering check failed: " + label)
    clean = run("clean")
    equal("saved_baseline_match", {tid: baseline[tid] for tid in clean}, clean)
    with scaled(entries, range(36), 1.0):
        equal("noop", clean, run("noop_scale1"))
    with scaled(entries, range(36), 0.0):
        zero = run("all_adapter_scalings_zero")
    with model.disable_adapter():
        disabled = run("adapter_disabled")
    equal("all_zero_matches_disabled", zero, disabled)
    # A partial intervention verifies module addressing and restoration; no
    # requirement that predictions change, and no selection based on effects.
    with scaled(entries, BLOCKS["L00_05"], 0.0):
        run("first_block_zero_engineering_only")
    equal("restored", clean, run("after_restore"))
    assert_scales(entries)
    report["status"] = "PASS_FOR_THIS_ENGINEERING_SCOPE"
    d.old.atomic_json(out, report)
    return report


def worker(args, base, d):
    saved = d.old.read_json(args.output_dir / "run_config.json")
    scan, digest = saved["configuration"], saved["config_hash"]
    if (d.old.object_hash(scan) != digest or scan["script_sha256"] != d.old.sha256(__file__)
            or scan["baseline_helper_sha256"] != d.old.sha256(HERE / BASELINE)
            or scan["blocks_zero_based"] != BLOCKS or scan["confirmation_inference"] is not False):
        raise ValueError("Frozen scan settings changed")
    cfg = scan["runtime_configuration"]
    for path, h in scan["baseline_source_sha256"].items():
        if d.old.sha256(path) != h:
            raise ValueError("Baseline source changed: " + path)
    _, bundle, baselines, _ = read_baseline(Path(scan["baseline_dir"]), base, d)
    model_id = args.worker
    folder = args.output_dir / model_id
    folder.mkdir(parents=True, exist_ok=True)
    with d.old.process_lock(args.output_dir / "gpu_worker.lock"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel, LoraConfig
        d.runtime.torch = torch
        if {n: metadata.version(n) for n in cfg["packages"]} != cfg["packages"]:
            raise ValueError("Runtime packages changed")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        d.old.atomic_json(folder / "cuda_check.json", d.old.initialize_cuda(torch))
        torch.manual_seed(0)
        path = Path(cfg["model_path"])
        for name, expected in cfg["base_weights"].items():
            stat = (path / name).stat()
            if stat.st_size != expected["bytes"] or stat.st_mtime_ns != expected["mtime_ns"]:
                raise ValueError("Base weights changed after controller preflight")
        for name, h in cfg["small_model_files"].items():
            if d.old.sha256(path / name) != h:
                raise ValueError("Tokenizer/config changed")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        prepared = {}
        for arm in ARMS:
            rows = bundle["rows"][arm]
            inputs = [{"trace_id": r["trace_id"], "messages": r["messages"][:-1]} for r in rows]
            d.runtime.prepare_samples(tokenizer, inputs, 1024)
            audit = base.input_audit(inputs, rows, bundle["tokens"][arm], tokenizer, d)
            if audit != d.old.read_json(Path(scan["baseline_dir"]) / model_id / arm / "input_audit.json"):
                raise ValueError("Prepared prompts differ from saved baseline")
            prepared[arm] = inputs
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
            quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
        if (getattr(model.config, "_attn_implementation", None) != cfg["expected_attention_backend"]
                or d.old.stable(model.generation_config.to_dict()) != d.old.stable(cfg["generation_config"])):
            raise ValueError("Attention/generation backend differs")
        adapter = cfg["adapters"][model_id]
        adapter_dir = Path(adapter["path"])
        for filename, key in (("adapter_model.safetensors", "weight_sha256"), ("adapter_config.json", "config_sha256")):
            if d.old.sha256(adapter_dir / filename) != adapter[key]:
                raise ValueError("Adapter changed")
        config = d.old.read_json(adapter_dir / "adapter_config.json")
        known = {f.name for f in fields(LoraConfig)}
        extra = {k: v for k, v in config.items() if k not in known}
        if any(not (v is None or v is False or v == {} or v == []) for v in extra.values()):
            raise ValueError("Unsupported active LoRA options")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        model.eval(); model.config.use_cache = True
        entries = inventory(model)
        d.old.atomic_json(folder / "module_inventory.json", [{k: v for k, v in e.items() if k != "module"} for e in entries])
        device = model.get_input_embeddings().weight.device
        for arm in ARMS:
            print(f"[{model_id}/{arm}] engineering checks (one whole quartet) ...", flush=True)
            engineering(model, tokenizer, prepared[arm], bundle["rows"][arm], baselines[model_id][arm],
                        entries, device, base, d, torch, folder / (arm+"_engineering.json"))
            print(f"[{model_id}/{arm}] engineering PASS; verifying all saved candidate scores ...", flush=True)
            for i, item in enumerate(prepared[arm]):
                now = score_candidates(model, item, device, torch)
                if not scores_equal(baselines[model_id][arm][item["trace_id"]], now, d):
                    raise ValueError("Clean score drift on " + item["trace_id"])
                if (i+1) % 64 == 0:
                    print(f"[{model_id}/{arm}] clean {i+1}/{len(prepared[arm])}", flush=True)
            for block, layers in BLOCKS.items():
                target = folder / arm / block
                identity = {"config_hash": digest, "model_id": model_id, "arm": arm, "block": block, "scale": 0.0}
                results = read_saved(target / "samples", bundle["rows"][arm], identity, d)
                print(f"[{model_id}/{arm}/{block}] saved={len(results)}/{len(prepared[arm])}", flush=True)
                with scaled(entries, layers, 0.0):
                    # Recheck a saved result on resume before trusting any skipped samples.
                    if results:
                        index = next(i for i, item in enumerate(prepared[arm]) if item["trace_id"] in results)
                        now = score_candidates(model, prepared[arm][index], device, torch)
                        if not scores_equal(results[prepared[arm][index]["trace_id"]], now, d):
                            raise ValueError("Intervention score changed on resume")
                    for i, item in enumerate(prepared[arm]):
                        tid = item["trace_id"]
                        if tid in results:
                            continue
                        value = score_candidates(model, item, device, torch)
                        validate_score(value, tid, d)
                        d.old.atomic_json(target / "samples" / f"{i:04d}.json", {"identity": identity, "trace_id": tid, "result": value})
                        results[tid] = value
                        if len(results) % 64 == 0 or len(results) == 1:
                            print(f"[{model_id}/{arm}/{block}] {len(results)}/{len(prepared[arm])}", flush=True)
                            d.old.atomic_json(folder / "progress.json", {**identity, "completed": len(results), "total": len(prepared[arm])})
                restored = score_candidates(model, prepared[arm][0], device, torch)
                if not scores_equal(baselines[model_id][arm][prepared[arm][0]["trace_id"]], restored, d):
                    raise ValueError("Restoration failed after " + block)
                m = aggregate(bundle["rows"][arm], baselines[model_id][arm], results, d)
                m.update(identity=identity, restored_probe_pass=True)
                d.old.atomic_json(target / "metrics.json", m)
                print(f"[{model_id}/{arm}/{block}] E={m['E']:+.3f} delta_B={m['delta_B']:+.3f}", flush=True)
        assert_scales(entries)
        if d.old.sha256(adapter_dir / "adapter_model.safetensors") != adapter["weight_sha256"]:
            raise ValueError("Adapter file changed during scan")
        d.old.atomic_json(folder / "complete.json", {"config_hash": digest, "model_id": model_id,
            "adapter_file_unchanged": True, "all_scalings_restored": True,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(0)/1024**3})
        print(f"[{model_id}] COMPLETE", flush=True)


def publish(out, digest, baseline_cfg, bundle, baselines, d, failed_model=None):
    lines = ["=== E2 COARSE LORA SCAN SUMMARY ===", "Discovery only. Layer indices are ZERO-BASED.",
             "E = D_clean - D_off; delta_B = B_off - B_clean. Candidate scores only.",
             "model task block Dclean Doff E delta_B Q4clean->off(%) boolE"]
    models = {}
    for model in MODELS:
        if model == failed_model:
            lines.append(model + ": CURRENT_ATTEMPT_FAILED (saved scores preserved)")
            continue
        done = out / model / "complete.json"
        if not done.exists() or d.old.read_json(done).get("config_hash") != digest:
            lines.append(model + ": NOT_COMPLETED"); continue
        models[model] = {}
        for arm in ARMS:
            models[model][arm] = {}
            for block in BLOCKS:
                folder = out / model / arm / block
                identity = {"config_hash": digest, "model_id": model, "arm": arm, "block": block, "scale": 0.0}
                values = read_saved(folder / "samples", bundle["rows"][arm], identity, d)
                m = aggregate(bundle["rows"][arm], baselines[model][arm], values, d)
                if d.old.read_json(folder / "metrics.json").get("restored_probe_pass") is not True:
                    raise ValueError("Missing restored-probe check")
                models[model][arm][block] = m
                lines.append(f"{model} {arm} {block} {m['D_clean']:.3f} {m['D_off']:.3f} {m['E']:+.3f} "
                    f"{m['delta_B']:+.3f} {m['Q4_clean']*100:.2f}->{m['Q4_off']*100:.2f} {m['boolean_E']:+.3f}")
    lines += [f"Completed models: {len(models)}/2", "No full-scan native output, no confirmation, no automatic head selection.",
              "Saved: " + str(out / "summary.json")]
    d.old.atomic_json(out / "summary.json", {"config_hash": digest, "models": models,
        "complete": len(models) == 2, "confirmation_inference": False, "native_scan": False})
    text = "\n".join(lines)+"\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.baseline_dir, args.root = args.baseline_dir.resolve(), args.root.resolve()
    args.output_dir = (args.output_dir or args.baseline_dir.with_name(args.baseline_dir.name+"_coarse_v1")).resolve()
    base, d = dependencies()
    if args.output_dir == args.baseline_dir or args.output_dir.is_relative_to(args.baseline_dir):
        raise ValueError("Output must be outside frozen baseline")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        try:
            worker(args, base, d)
            return 0
        except Exception as exc:
            d.old.atomic_json(args.output_dir / args.worker / "error.json", {"error": str(exc), "traceback": traceback.format_exc()})
            print(f"[{args.worker}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            return 1
    try:
        with d.old.process_lock(args.output_dir / "controller.lock"):
            print("Reproducing discovery baseline; checking frozen identities ...", flush=True)
            baseline_cfg, bundle, baselines, hashes = read_baseline(args.baseline_dir, base, d)
            cfg = scan_identity(args, baseline_cfg, bundle, hashes, base, d)
            digest = base.save_configuration(args.output_dir, cfg, d)
            print("Preflight PASS. Output:", args.output_dir, flush=True)
            if args.check_only:
                return 0
            for model in MODELS:
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--baseline-dir", str(args.baseline_dir),
                           "--output-dir", str(args.output_dir), "--root", str(args.root), "--worker", model]
                if subprocess.run(command, check=False).returncode:
                    publish(args.output_dir, digest, baseline_cfg, bundle, baselines, d, failed_model=model)
                    raise RuntimeError("Worker stopped; read its error.json; completed scores preserved")
            publish(args.output_dir, digest, baseline_cfg, bundle, baselines, d)
            print("E2_COARSE_SCAN_COMPLETE", flush=True)
    except Exception as exc:
        d.old.atomic_json(args.output_dir / "controller_error.json", {"error": str(exc), "traceback": traceback.format_exc()})
        print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
