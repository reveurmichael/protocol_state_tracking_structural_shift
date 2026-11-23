"""Discovery-only, coarse-selected single-layer LoRA scan.

Requires the frozen coarse script and its original helpers beside this file.
Reproduces every coarse condition before selecting the union of each model's
two largest positive lookup E blocks. No confirmation content is opened.
No model weights are edited: only q/k/v/o LoRA scaling is temporarily zeroed.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
from importlib import metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
COARSE = "A5_E2_scan_layer_groups.py"
STAGE = "E2_discovery_individual_layer_scan"


def dependencies():
    spec = importlib.util.spec_from_file_location("fine_scan_coarse", HERE / COARSE)
    scan = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scan
    spec.loader.exec_module(scan)
    base, d = scan.dependencies()
    return scan, base, d


def select_layers(models, scan):
    """Selection is on discovery lookup E, not Q4, B, or history performance."""
    chosen, rankings = {}, {}
    for model in scan.MODELS:
        vals = models[model]["lookup"]
        if set(vals) != set(scan.BLOCKS):
            raise ValueError("Selection requires all six coarse lookup conditions")
        ranking = sorted(scan.BLOCKS, key=lambda b: (-vals[b]["E"], scan.BLOCKS[b][0]))
        positive = [b for b in ranking if vals[b]["E"] > 0]
        if len(positive) < 2:
            raise ValueError("Fewer than two positive lookup blocks; this fine-scan plan is not applicable")
        chosen[model] = positive[:2]
        rankings[model] = [{"block": b, "E": vals[b]["E"], "delta_B": vals[b]["delta_B"],
                            "boolean_E": vals[b]["boolean_E"]} for b in ranking]
    layers = sorted({i for blocks in chosen.values() for b in blocks for i in scan.BLOCKS[b]})
    return {"rule": "Union of top two positive lookup E blocks per model; ties by smaller layer index",
            "selected_blocks_by_model": chosen, "rankings": rankings, "layers_zero_based": layers,
            "selection_data": "Previously inspected discovery; exploratory selection, not preregistration",
            "primary_readout": "Full-candidate lookup E; Boolean E and delta_B retained as secondary",
            "confirmation_used": False, "automatic_head_selection": False}


def read_coarse(folder, scan, base, d):
    saved = d.old.read_json(folder / "run_config.json")
    cfg, digest = saved["configuration"], saved["config_hash"]
    if (d.old.object_hash(cfg) != digest or cfg.get("stage") != "E2_discovery_coarse_layer_scan"
            or cfg.get("script_sha256") != d.old.sha256(HERE / COARSE)
            or cfg.get("baseline_helper_sha256") != d.old.sha256(HERE / scan.BASELINE)
            or cfg.get("blocks_zero_based") != scan.BLOCKS or cfg.get("scale_factor") != 0.0
            or cfg.get("models") != list(scan.MODELS) or cfg.get("arms") != list(scan.ARMS)
            or cfg.get("confirmation_inference") is not False):
        raise ValueError("Coarse configuration/helper does not match the completed design")
    summary = d.old.read_json(folder / "summary.json")
    if (summary.get("config_hash") != digest or summary.get("complete") is not True
            or set(summary.get("models", {})) != set(scan.MODELS)
            or summary.get("confirmation_inference") is not False or summary.get("native_scan") is not False):
        raise ValueError("Both coarse models must be complete")
    for path, h in cfg["baseline_source_sha256"].items():
        if d.old.sha256(path) != h:
            raise ValueError("Baseline bound by coarse run has changed: " + path)
    baseline_dir = Path(cfg["baseline_dir"])
    baseline_cfg, bundle, baselines, baseline_hashes = scan.read_baseline(baseline_dir, base, d)
    baseline_hashes[str(baseline_dir / "summary.json")] = d.old.sha256(baseline_dir / "summary.json")
    hashes = {}
    def bind(path):
        hashes[str(path)] = d.old.sha256(path)
    bind(folder / "run_config.json")
    bind(folder / "summary.json")
    models = {}
    for model in scan.MODELS:
        done_path = folder / model / "complete.json"
        done = d.old.read_json(done_path)
        if (done.get("config_hash") != digest or done.get("model_id") != model
                or done.get("all_scalings_restored") is not True or done.get("adapter_file_unchanged") is not True):
            raise ValueError("Missing successful coarse completion/restoration")
        bind(done_path)
        models[model] = {}
        for arm in scan.ARMS:
            engineering = folder / model / (arm + "_engineering.json")
            if d.old.read_json(engineering).get("status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
                raise ValueError("Coarse engineering controls did not pass")
            bind(engineering)
            models[model][arm] = {}
            for block in scan.BLOCKS:
                target = folder / model / arm / block
                identity = {"config_hash": digest, "model_id": model, "arm": arm, "block": block, "scale": 0.0}
                values = scan.read_saved(target / "samples", bundle["rows"][arm], identity, d)
                reproduced = scan.aggregate(bundle["rows"][arm], baselines[model][arm], values, d)
                metrics = d.old.read_json(target / "metrics.json")
                if metrics.get("identity") != identity or metrics.get("restored_probe_pass") is not True:
                    raise ValueError("Coarse condition restoration/identity missing")
                for key, value in reproduced.items():
                    if d.old.stable(metrics.get(key)) != d.old.stable(value):
                        raise ValueError("Coarse condition does not reproduce: " + model + "/" + arm + "/" + block)
                if d.old.stable(summary["models"][model][arm][block]) != d.old.stable(reproduced):
                    raise ValueError("Coarse summary does not reproduce")
                bind(target / "metrics.json")
                for path in sorted((target / "samples").glob("*.json")):
                    bind(path)
                models[model][arm][block] = reproduced
        print(f"Verified coarse {model}: 12/12 conditions, all 384 inputs per condition", flush=True)
    return cfg, baseline_cfg, bundle, baselines, baseline_hashes, hashes, select_layers(models, scan)


def fine_identity(args, coarse_cfg, baseline_cfg, bundle, baseline_hashes, coarse_hashes, selection, scan, base, d):
    # Reuses the already audited environment/model-content identity procedure.
    cfg = scan.scan_identity(args, baseline_cfg, bundle, baseline_hashes, base, d)
    runtime = cfg["runtime_configuration"]
    previous = coarse_cfg["runtime_configuration"]
    for key in ("packages", "model_path", "small_model_files", "adapters", "expected_attention_backend",
                "quantization", "generation_config", "helper_hashes"):
        if d.old.stable(runtime[key]) != d.old.stable(previous[key]):
            raise ValueError("Runtime differs from coarse scan: " + key)
    if {n: v["sha256"] for n, v in runtime["base_weights"].items()} != {
            n: v["sha256"] for n, v in previous["base_weights"].items()}:
        raise ValueError("Base weights differ from coarse scan")
    cfg.update(stage=STAGE, script_sha256=d.old.sha256(__file__),
               coarse_helper_sha256=d.old.sha256(HERE / COARSE), coarse_dir=str(args.coarse_dir),
               coarse_source_sha256=coarse_hashes, selection=selection,
               blocks_zero_based={f"L{i:02d}": [i] for i in selection["layers_zero_based"]},
               primary="Single-layer lookup E = D_clean - D_off; no confirmatory inference",
               secondary="delta_B, Boolean E, Q4 and same-layer history effects; no alternate selection",
               intervention="One layer's q/k/v/o LoRA updates zeroed at every input position; base layer remains active")
    return cfg


def validate_configuration(saved, scan, d):
    cfg, digest = saved["configuration"], saved["config_hash"]
    expected = {f"L{i:02d}": [i] for i in cfg["selection"]["layers_zero_based"]}
    if (d.old.object_hash(cfg) != digest or cfg.get("stage") != STAGE
            or cfg["script_sha256"] != d.old.sha256(__file__)
            or cfg["coarse_helper_sha256"] != d.old.sha256(HERE / COARSE)
            or cfg["baseline_helper_sha256"] != d.old.sha256(HERE / scan.BASELINE)
            or cfg["blocks_zero_based"] != expected or cfg["confirmation_inference"] is not False
            or cfg["scale_factor"] != 0.0 or not expected):
        raise ValueError("Frozen single-layer scan configuration changed")
    for sources in (cfg["baseline_source_sha256"], cfg["coarse_source_sha256"]):
        for path, h in sources.items():
            if d.old.sha256(path) != h:
                raise ValueError("Frozen source changed: " + path)
    return cfg, digest


def worker(args, scan, base, d):
    cfg, digest = validate_configuration(d.old.read_json(args.output_dir / "run_config.json"), scan, d)
    _, bundle, baselines, _ = scan.read_baseline(Path(cfg["baseline_dir"]), base, d)
    runtime = cfg["runtime_configuration"]
    model_id = args.worker
    folder = args.output_dir / model_id
    folder.mkdir(parents=True, exist_ok=True)
    with d.old.process_lock(args.output_dir / "gpu_worker.lock"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel, LoraConfig
        d.runtime.torch = torch
        if {n: metadata.version(n) for n in runtime["packages"]} != runtime["packages"]:
            raise ValueError("Runtime packages changed")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        d.old.atomic_json(folder / "cuda_check.json", d.old.initialize_cuda(torch))
        torch.manual_seed(0)
        path = Path(runtime["model_path"])
        for name, expected in runtime["base_weights"].items():
            stat = (path / name).stat()
            if stat.st_size != expected["bytes"] or stat.st_mtime_ns != expected["mtime_ns"]:
                raise ValueError("Base weights changed after controller preflight")
        for name, h in runtime["small_model_files"].items():
            if d.old.sha256(path / name) != h:
                raise ValueError("Tokenizer/config changed")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        prepared = {}
        for arm in scan.ARMS:
            rows = bundle["rows"][arm]
            inputs = [{"trace_id": r["trace_id"], "messages": r["messages"][:-1]} for r in rows]
            d.runtime.prepare_samples(tokenizer, inputs, 1024)
            audit = base.input_audit(inputs, rows, bundle["tokens"][arm], tokenizer, d)
            if audit != d.old.read_json(Path(cfg["baseline_dir"]) / model_id / arm / "input_audit.json"):
                raise ValueError("Prepared prompts differ from baseline")
            prepared[arm] = inputs
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
            quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
        if (getattr(model.config, "_attn_implementation", None) != runtime["expected_attention_backend"]
                or d.old.stable(model.generation_config.to_dict()) != d.old.stable(runtime["generation_config"])):
            raise ValueError("Attention/generation backend differs")
        adapter = runtime["adapters"][model_id]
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
        model.eval()
        model.config.use_cache = True
        entries = scan.inventory(model)
        d.old.atomic_json(folder / "module_inventory.json", [{k: v for k, v in e.items() if k != "module"} for e in entries])
        device = model.get_input_embeddings().weight.device
        for arm in scan.ARMS:
            print(f"[{model_id}/{arm}] engineering controls, then full clean-score replay ...", flush=True)
            scan.engineering(model, tokenizer, prepared[arm], bundle["rows"][arm], baselines[model_id][arm],
                             entries, device, base, d, torch, folder / (arm + "_engineering.json"))
            for i, item in enumerate(prepared[arm]):
                now = scan.score_candidates(model, item, device, torch)
                if not scan.scores_equal(baselines[model_id][arm][item["trace_id"]], now, d):
                    raise ValueError("Clean score drift on " + item["trace_id"])
                if (i + 1) % 64 == 0:
                    print(f"[{model_id}/{arm}] clean {i+1}/{len(prepared[arm])}", flush=True)
            for block, layers in cfg["blocks_zero_based"].items():
                target = folder / arm / block
                identity = {"config_hash": digest, "model_id": model_id, "arm": arm, "block": block, "scale": 0.0}
                results = scan.read_saved(target / "samples", bundle["rows"][arm], identity, d)
                print(f"[{model_id}/{arm}/{block}] saved={len(results)}/{len(prepared[arm])}", flush=True)
                with scan.scaled(entries, layers, 0.0):
                    if results:
                        index = next(i for i, item in enumerate(prepared[arm]) if item["trace_id"] in results)
                        now = scan.score_candidates(model, prepared[arm][index], device, torch)
                        if not scan.scores_equal(results[prepared[arm][index]["trace_id"]], now, d):
                            raise ValueError("Intervention score changed on resume")
                    for i, item in enumerate(prepared[arm]):
                        tid = item["trace_id"]
                        if tid in results:
                            continue
                        value = scan.score_candidates(model, item, device, torch)
                        scan.validate_score(value, tid, d)
                        d.old.atomic_json(target / "samples" / f"{i:04d}.json", {"identity": identity, "trace_id": tid, "result": value})
                        results[tid] = value
                        if len(results) % 64 == 0 or len(results) == 1:
                            print(f"[{model_id}/{arm}/{block}] {len(results)}/{len(prepared[arm])}", flush=True)
                            d.old.atomic_json(folder / "progress.json", {**identity, "completed": len(results), "total": len(prepared[arm])})
                restored = scan.score_candidates(model, prepared[arm][0], device, torch)
                if not scan.scores_equal(baselines[model_id][arm][prepared[arm][0]["trace_id"]], restored, d):
                    raise ValueError("Restoration failed after " + block)
                m = scan.aggregate(bundle["rows"][arm], baselines[model_id][arm], results, d)
                m.update(identity=identity, restored_probe_pass=True)
                d.old.atomic_json(target / "metrics.json", m)
                print(f"[{model_id}/{arm}/{block}] E={m['E']:+.3f} delta_B={m['delta_B']:+.3f}", flush=True)
        scan.assert_scales(entries)
        if d.old.sha256(adapter_dir / "adapter_model.safetensors") != adapter["weight_sha256"]:
            raise ValueError("Adapter file changed during scan")
        d.old.atomic_json(folder / "complete.json", {"config_hash": digest, "model_id": model_id,
            "adapter_file_unchanged": True, "all_scalings_restored": True,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(0)/1024**3})
        print(f"[{model_id}] COMPLETE", flush=True)


def publish(out, cfg, digest, bundle, baselines, scan, d, failed_model=None):
    lines = ["=== E2 INDIVIDUAL LAYER SCAN SUMMARY ===", "Discovery-selected layers; ZERO-BASED indices; candidate scores only.",
             "E=Dclean-Doff; dB=Boff-Bclean. Q4 is diagnostic quartet accuracy, not native EM.",
             "model layer lookup_E lookup_dB lookup_boolE lookup_Q4clean->off(%) history_E history_dB"]
    models = {}
    for model in scan.MODELS:
        if model == failed_model:
            lines.append(model + ": CURRENT_ATTEMPT_FAILED (saved scores preserved)")
            continue
        done = out / model / "complete.json"
        if not done.exists() or d.old.read_json(done).get("config_hash") != digest:
            lines.append(model + ": NOT_COMPLETED")
            continue
        models[model] = {}
        for arm in scan.ARMS:
            models[model][arm] = {}
            for block in cfg["blocks_zero_based"]:
                folder = out / model / arm / block
                identity = {"config_hash": digest, "model_id": model, "arm": arm, "block": block, "scale": 0.0}
                values = scan.read_saved(folder / "samples", bundle["rows"][arm], identity, d)
                m = scan.aggregate(bundle["rows"][arm], baselines[model][arm], values, d)
                saved = d.old.read_json(folder / "metrics.json")
                if saved.get("restored_probe_pass") is not True or saved.get("identity") != identity:
                    raise ValueError("Missing condition restoration check")
                models[model][arm][block] = m
        for block in cfg["blocks_zero_based"]:
            a, b = models[model]["lookup"][block], models[model]["history"][block]
            lines.append(f"{model} {block} {a['E']:+.3f} {a['delta_B']:+.3f} {a['boolean_E']:+.3f} "
                         f"{a['Q4_clean']*100:.2f}->{a['Q4_off']*100:.2f} {b['E']:+.3f} {b['delta_B']:+.3f}")
    lines += [f"Completed models: {len(models)}/2", "No full-scan native output, no confirmation, no automatic head selection.",
              "Group effects need not equal sums of individual-layer effects.", "Saved: " + str(out / "summary.json")]
    d.old.atomic_json(out / "summary.json", {"stage": STAGE, "config_hash": digest, "selection": cfg["selection"],
        "models": models, "complete": len(models) == 2, "confirmation_inference": False, "native_scan": False})
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--worker", choices=("seed44", "seed46"), help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.coarse_dir, args.root = args.coarse_dir.resolve(), args.root.resolve()
    args.output_dir = (args.output_dir or args.coarse_dir.with_name(args.coarse_dir.name + "_fine_v1")).resolve()
    scan, base, d = dependencies()
    if args.output_dir == args.coarse_dir or args.output_dir.is_relative_to(args.coarse_dir):
        raise ValueError("Output must be outside frozen coarse results")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        try:
            worker(args, scan, base, d)
            return 0
        except Exception as exc:
            d.old.atomic_json(args.output_dir / args.worker / "error.json", {"error": str(exc), "traceback": traceback.format_exc()})
            print(f"[{args.worker}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            return 1
    try:
        with d.old.process_lock(args.output_dir / "controller.lock"):
            print("Reproducing completed coarse scan and baseline (discovery only) ...", flush=True)
            cc, bc, bundle, baselines, bh, ch, selection = read_coarse(args.coarse_dir, scan, base, d)
            args.baseline_dir = Path(cc["baseline_dir"])
            if args.output_dir == args.baseline_dir or args.output_dir.is_relative_to(args.baseline_dir):
                raise ValueError("Output must be outside frozen baseline")
            cfg = fine_identity(args, cc, bc, bundle, bh, ch, selection, scan, base, d)
            digest = base.save_configuration(args.output_dir, cfg, d)
            d.old.atomic_json(args.output_dir / "selection.json", {"config_hash": digest, **selection})
            print("Preflight PASS. Selected layers (zero-based):", selection["layers_zero_based"], flush=True)
            print("Output:", args.output_dir, flush=True)
            if args.check_only:
                return 0
            for model in scan.MODELS:
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--coarse-dir", str(args.coarse_dir),
                           "--output-dir", str(args.output_dir), "--root", str(args.root), "--worker", model]
                if subprocess.run(command, check=False).returncode:
                    publish(args.output_dir, cfg, digest, bundle, baselines, scan, d, failed_model=model)
                    raise RuntimeError("Worker stopped; read its error.json; completed scores preserved")
            publish(args.output_dir, cfg, digest, bundle, baselines, scan, d)
            print("E2_FINE_SCAN_COMPLETE", flush=True)
    except Exception as exc:
        d.old.atomic_json(args.output_dir / "controller_error.json", {"error": str(exc), "traceback": traceback.format_exc()})
        print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
