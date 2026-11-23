"""Discovery-selected per-projection LoRA scan. No confirmation inference.

All original A5 helper scripts must remain alongside this file, unchanged.
Selection is exploratory: union of each seed's two highest positive lookup E
individual layers. Disable one q/k/v/o LoRA update, keeping base projection.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import fields
from importlib import metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
FINE = "A5_E2_scan_individual_layers.py"
STAGE = "E2_discovery_projection_scan"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def dependencies():
    spec = importlib.util.spec_from_file_location("projection_fine", HERE / FINE)
    fine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fine
    spec.loader.exec_module(fine)
    scan, base, d = fine.dependencies()
    return fine, scan, base, d


def select_layers(models, layer_blocks, scan):
    chosen, rankings = {}, {}
    for model in scan.MODELS:
        values = models[model]["lookup"]
        if set(values) != set(layer_blocks):
            raise ValueError("Every scanned individual layer is required for selection")
        ranking = sorted(values, key=lambda b: (-values[b]["E"], layer_blocks[b][0]))
        positive = [b for b in ranking if values[b]["E"] > 0]
        if len(positive) < 2:
            raise ValueError("Fewer than two positive-E layers; this projection plan is not applicable")
        chosen[model] = positive[:2]
        rankings[model] = [{"layer": layer_blocks[b][0], **{k: values[b][k] for k in
            ("E", "delta_B", "boolean_E", "Q4_clean", "Q4_off")}} for b in ranking]
    layers = sorted({layer_blocks[b][0] for blocks in chosen.values() for b in blocks})
    return {"rule": "Union of two largest positive full-candidate lookup E layers per seed; ties by lower index",
            "selected_layers_by_model": {m: [layer_blocks[b][0] for b in bs] for m, bs in chosen.items()},
            "rankings": rankings, "layers_zero_based": layers, "projections": list(PROJECTIONS),
            "selection_data": "Already inspected discovery; exploratory selection, not preregistration",
            "confirmation_used": False, "automatic_head_selection": False}


def conditions_for(selection):
    return {f"L{layer:02d}_{p}": {"layer": layer, "projection": p}
            for layer in selection["layers_zero_based"] for p in PROJECTIONS}


def read_fine(folder, fine, scan, base, d):
    cfg, digest = fine.validate_configuration(d.old.read_json(folder / "run_config.json"), scan, d)
    summary = d.old.read_json(folder / "summary.json")
    if (summary.get("stage") != fine.STAGE or summary.get("complete") is not True
            or summary.get("config_hash") != digest or set(summary.get("models", {})) != set(scan.MODELS)
            or summary.get("confirmation_inference") is not False or summary.get("native_scan") is not False
            or summary.get("selection") != cfg["selection"]):
        raise ValueError("Both individual-layer models must be complete with the original selection")
    baseline_dir = Path(cfg["baseline_dir"])
    bc, bundle, baselines, bh = scan.read_baseline(baseline_dir, base, d)
    bh[str(baseline_dir / "summary.json")] = d.old.sha256(baseline_dir / "summary.json")
    hashes = dict(cfg["coarse_source_sha256"])
    hashes.update(cfg["baseline_source_sha256"])
    def bind(path):
        hashes[str(path)] = d.old.sha256(path)
    bind(folder / "run_config.json")
    bind(folder / "summary.json")
    models, all_values = {}, {}
    for model in scan.MODELS:
        done_path = folder / model / "complete.json"
        done = d.old.read_json(done_path)
        if (done.get("config_hash") != digest or done.get("model_id") != model
                or done.get("all_scalings_restored") is not True or done.get("adapter_file_unchanged") is not True):
            raise ValueError("Missing individual-layer completion/restoration")
        bind(done_path)
        models[model], all_values[model] = {}, {}
        for arm in scan.ARMS:
            engineering = folder / model / (arm + "_engineering.json")
            if d.old.read_json(engineering).get("status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
                raise ValueError("Individual-layer engineering controls did not pass")
            bind(engineering)
            models[model][arm], all_values[model][arm] = {}, {}
            for block in cfg["blocks_zero_based"]:
                target = folder / model / arm / block
                identity = {"config_hash": digest, "model_id": model, "arm": arm, "block": block, "scale": 0.0}
                values = scan.read_saved(target / "samples", bundle["rows"][arm], identity, d)
                reproduced = scan.aggregate(bundle["rows"][arm], baselines[model][arm], values, d)
                metrics = d.old.read_json(target / "metrics.json")
                if metrics.get("identity") != identity or metrics.get("restored_probe_pass") is not True:
                    raise ValueError("Individual-layer condition restoration/identity missing")
                if any(d.old.stable(metrics.get(k)) != d.old.stable(v) for k, v in reproduced.items()):
                    raise ValueError("Individual-layer metrics do not reproduce")
                if d.old.stable(summary["models"][model][arm][block]) != d.old.stable(reproduced):
                    raise ValueError("Individual-layer summary does not reproduce")
                bind(target / "metrics.json")
                for path in sorted((target / "samples").glob("*.json")):
                    bind(path)
                models[model][arm][block] = reproduced
                all_values[model][arm][block] = values
        print(f"Verified fine {model}: {len(cfg['blocks_zero_based'])*2} conditions, all discovery inputs", flush=True)
    selection = select_layers(models, cfg["blocks_zero_based"], scan)
    selected_values = {m: {a: {f"L{i:02d}": all_values[m][a][f"L{i:02d}"]
        for i in selection["layers_zero_based"]} for a in scan.ARMS} for m in scan.MODELS}
    return cfg, bc, bundle, baselines, bh, hashes, selection, selected_values


def projection_identity(args, fc, bc, bundle, bh, sources, selection, fine, scan, base, d):
    cfg = scan.scan_identity(args, bc, bundle, bh, base, d)
    runtime, previous = cfg["runtime_configuration"], fc["runtime_configuration"]
    for key in ("packages", "model_path", "small_model_files", "adapters", "expected_attention_backend",
                "quantization", "generation_config", "helper_hashes"):
        if d.old.stable(runtime[key]) != d.old.stable(previous[key]):
            raise ValueError("Runtime differs from individual-layer scan: " + key)
    if {n: v["sha256"] for n, v in runtime["base_weights"].items()} != {
            n: v["sha256"] for n, v in previous["base_weights"].items()}:
        raise ValueError("Base content changed")
    cfg.pop("blocks_zero_based")
    cfg.update(stage=STAGE, script_sha256=d.old.sha256(__file__),
        fine_helper_sha256=d.old.sha256(HERE / FINE), coarse_helper_sha256=d.old.sha256(HERE / fine.COARSE),
        fine_dir=str(args.fine_dir), fine_config_hash=d.old.object_hash(fc), source_sha256=sources,
        selection=selection, conditions=conditions_for(selection),
        primary="Per-projection lookup E; exploratory discovery only",
        secondary="delta_B, Boolean E, Q4, paired history effects; full denominators",
        intervention="One unmerged LoRA projection update zeroed at all input positions; base projection active",
        engineering="Original generation controls plus new per-module no-op, exception restoration, and all-four projection parity to frozen layer scan")
    return cfg


def validate_configuration(saved, fine, scan, d):
    cfg, digest = saved["configuration"], saved["config_hash"]
    if (d.old.object_hash(cfg) != digest or cfg.get("stage") != STAGE
            or cfg.get("script_sha256") != d.old.sha256(__file__)
            or cfg.get("fine_helper_sha256") != d.old.sha256(HERE / FINE)
            or cfg.get("coarse_helper_sha256") != d.old.sha256(HERE / fine.COARSE)
            or cfg.get("baseline_helper_sha256") != d.old.sha256(HERE / scan.BASELINE)
            or cfg.get("conditions") != conditions_for(cfg["selection"])
            or cfg.get("models") != list(scan.MODELS) or cfg.get("arms") != list(scan.ARMS)
            or cfg.get("confirmation_inference") is not False or cfg.get("scale_factor") != 0.0):
        raise ValueError("Projection configuration/helper mismatch")
    for mapping in (cfg["baseline_source_sha256"], cfg["source_sha256"]):
        for path, expected in mapping.items():
            if d.old.sha256(path) != expected:
                raise ValueError("Frozen source changed: " + path)
    return cfg, digest


@contextmanager
def scaled_projections(entries, targets, factor, scan):
    targets = set(targets)
    available = {(e["layer"], e["projection"]) for e in entries}
    if len(available) != len(entries) or not targets or not targets <= available or factor not in (0.0, 0.5, 1.0):
        raise ValueError("Invalid projection targets or scaling")
    scan.assert_scales(entries)
    def check():
        for e in entries:
            scale = factor if (e["layer"], e["projection"]) in targets else 1.0
            if e["module"].scaling[e["adapter"]] != e["original_scale"] * scale:
                raise RuntimeError("Unexpected projection scaling: " + e["name"])
    try:
        for e in entries:
            if (e["layer"], e["projection"]) in targets:
                e["module"].scaling[e["adapter"]] = e["original_scale"] * factor
        check()
        yield
        check()
    finally:
        for e in entries:
            e["module"].scaling[e["adapter"]] = e["original_scale"]
        scan.assert_scales(entries)


def projection_engineering(model, prepared, rows, clean, fine_values, layers, entries, device, scan, d, torch, path):
    gid = min(r["quartet_id"] for r in rows)
    indices = [i for i, r in enumerate(rows) if r["quartet_id"] == gid]
    if len(indices) != 4:
        raise ValueError("Engineering group must contain four cells")
    report = {"status": "INCOMPLETE", "trace_ids": [rows[i]["trace_id"] for i in indices], "layers": {}}
    def run():
        return {prepared[i]["trace_id"]: scan.score_candidates(model, prepared[i], device, torch) for i in indices}
    def matches(values, reference):
        return all(scan.scores_equal(reference[t], v, d) for t, v in values.items())
    for layer in layers:
        with scaled_projections(entries, [(layer, p) for p in PROJECTIONS], 0.0, scan):
            whole = run()
        if not matches(whole, fine_values[f"L{layer:02d}"]):
            raise ValueError("Four projection zeros do not reproduce frozen layer ablation")
        checks = {}
        for proj in PROJECTIONS:
            with scaled_projections(entries, [(layer, proj)], 1.0, scan):
                noop = run()
            if not matches(noop, clean):
                raise ValueError("Projection no-op changed candidate scores")
            # Exercise finally on the real module collection, without model mutation.
            class ExpectedInterruption(Exception):
                pass
            try:
                with scaled_projections(entries, [(layer, proj)], 0.0, scan):
                    raise ExpectedInterruption()
            except ExpectedInterruption:
                pass
            if not matches(run(), clean):
                raise ValueError("Projection restoration failed")
            checks[proj] = {"noop_matches_clean": True, "exception_restore_matches_clean": True}
        report["layers"][str(layer)] = {"whole_layer_matches_frozen": True, "whole_layer_scores": whole, "projections": checks}
        d.old.atomic_json(path, report)
    report["status"] = "PASS_FOR_THIS_ENGINEERING_SCOPE"
    report["scope"] = "Fixed first-ID quartet; candidate parity; native generation covered by original engineering controls"
    d.old.atomic_json(path, report)


def worker(args, fine, scan, base, d):
    cfg, digest = validate_configuration(d.old.read_json(args.output_dir / "run_config.json"), fine, scan, d)
    _, bundle, baselines, _ = scan.read_baseline(Path(cfg["baseline_dir"]), base, d)
    source_cfg = d.old.read_json(Path(cfg["fine_dir"]) / "run_config.json")
    if source_cfg["config_hash"] != cfg["fine_config_hash"]:
        raise ValueError("Fine configuration identity changed")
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
        fine_values = {}
        for arm in scan.ARMS:
            fine_values[arm] = {}
            for layer in cfg["selection"]["layers_zero_based"]:
                name = f"L{layer:02d}"
                identity = {"config_hash": cfg["fine_config_hash"], "model_id": model_id,
                            "arm": arm, "block": name, "scale": 0.0}
                fine_values[arm][name] = scan.read_saved(Path(cfg["fine_dir"]) / model_id / arm / name / "samples",
                                                       bundle["rows"][arm], identity, d)
        for arm in scan.ARMS:
            print(f"[{model_id}/{arm}] engineering controls, then full clean-score replay ...", flush=True)
            scan.engineering(model, tokenizer, prepared[arm], bundle["rows"][arm], baselines[model_id][arm],
                             entries, device, base, d, torch, folder / (arm + "_engineering.json"))
            projection_engineering(model, prepared[arm], bundle["rows"][arm], baselines[model_id][arm],
                                   fine_values[arm], cfg["selection"]["layers_zero_based"], entries, device,
                                   scan, d, torch, folder / (arm + "_projection_engineering.json"))
            print(f"[{model_id}/{arm}] projection engineering PASS; verifying all clean scores ...", flush=True)
            for i, item in enumerate(prepared[arm]):
                now = scan.score_candidates(model, item, device, torch)
                if not scan.scores_equal(baselines[model_id][arm][item["trace_id"]], now, d):
                    raise ValueError("Clean score drift on " + item["trace_id"])
                if (i + 1) % 64 == 0:
                    print(f"[{model_id}/{arm}] clean {i+1}/{len(prepared[arm])}", flush=True)
            for block, condition in cfg["conditions"].items():
                target = folder / arm / block
                identity = {"config_hash": digest, "model_id": model_id, "arm": arm, "block": block, "scale": 0.0}
                results = scan.read_saved(target / "samples", bundle["rows"][arm], identity, d)
                print(f"[{model_id}/{arm}/{block}] saved={len(results)}/{len(prepared[arm])}", flush=True)
                with scaled_projections(entries, [(condition["layer"], condition["projection"])], 0.0, scan):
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
    lines = ["=== E2 PROJECTION LORA SCAN SUMMARY ===", "Discovery only; ZERO-BASED layers; base projections remain active.",
             "E=Dclean-Doff; dB=Boff-Bclean. Candidate Q4 is not native EM.",
             "model component lookup_E lookup_dB lookup_boolE lookup_Q4clean->off(%) history_E history_dB"]
    models = {}
    for model in scan.MODELS:
        if model == failed_model:
            lines.append(model + ": CURRENT_ATTEMPT_FAILED (saved scores preserved)")
            continue
        done_path = out / model / "complete.json"
        done = d.old.read_json(done_path) if done_path.exists() else {}
        if (done.get("config_hash") != digest or done.get("all_scalings_restored") is not True
                or done.get("adapter_file_unchanged") is not True):
            lines.append(model + ": NOT_COMPLETED")
            continue
        models[model] = {}
        for arm in scan.ARMS:
            if d.old.read_json(out / model / (arm + "_projection_engineering.json")).get("status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
                raise ValueError("Missing projection engineering checks")
            models[model][arm] = {}
            for name in cfg["conditions"]:
                target = out / model / arm / name
                identity = {"config_hash": digest, "model_id": model, "arm": arm, "block": name, "scale": 0.0}
                values = scan.read_saved(target / "samples", bundle["rows"][arm], identity, d)
                m = scan.aggregate(bundle["rows"][arm], baselines[model][arm], values, d)
                saved = d.old.read_json(target / "metrics.json")
                if (saved.get("identity") != identity or saved.get("restored_probe_pass") is not True
                        or any(d.old.stable(saved.get(k)) != d.old.stable(v) for k, v in m.items())):
                    raise ValueError("Projection metrics/restoration do not reproduce")
                models[model][arm][name] = m
        for name in cfg["conditions"]:
            a, b = models[model]["lookup"][name], models[model]["history"][name]
            lines.append(f"{model} {name} {a['E']:+.3f} {a['delta_B']:+.3f} {a['boolean_E']:+.3f} "
                         f"{a['Q4_clean']*100:.2f}->{a['Q4_off']*100:.2f} {b['E']:+.3f} {b['delta_B']:+.3f}")
    lines += [f"Completed models: {len(models)}/2", "No full-scan native output, no confirmation, no head selection.",
              "Projection effects are not an additive decomposition of layer effects.", "Saved: " + str(out / "summary.json")]
    d.old.atomic_json(out / "summary.json", {"stage": STAGE, "config_hash": digest, "selection": cfg["selection"],
        "models": models, "complete": len(models) == 2, "confirmation_inference": False, "native_scan": False})
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fine-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--worker", choices=("seed44", "seed46"), help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.fine_dir, args.root = args.fine_dir.resolve(), args.root.resolve()
    args.output_dir = (args.output_dir or args.fine_dir.with_name(args.fine_dir.name + "_projections_v1")).resolve()
    fine, scan, base, d = dependencies()
    if args.output_dir == args.fine_dir or args.output_dir.is_relative_to(args.fine_dir):
        raise ValueError("Output must be outside frozen individual-layer results")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        try:
            worker(args, fine, scan, base, d)
            return 0
        except Exception as exc:
            d.old.atomic_json(args.output_dir / args.worker / "error.json", {"error": str(exc), "traceback": traceback.format_exc()})
            print(f"[{args.worker}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            return 1
    try:
        with d.old.process_lock(args.output_dir / "controller.lock"):
            print("Reproducing individual-layer discovery results and checking sources ...", flush=True)
            fc, bc, bundle, baselines, bh, sources, selection, _ = read_fine(args.fine_dir, fine, scan, base, d)
            args.baseline_dir = Path(fc["baseline_dir"])
            for source in (args.baseline_dir, Path(fc["coarse_dir"]), Path(bc["data_dir"])):
                if args.output_dir == source or args.output_dir.is_relative_to(source):
                    raise ValueError("Output must be outside frozen sources")
            cfg = projection_identity(args, fc, bc, bundle, bh, sources, selection, fine, scan, base, d)
            digest = base.save_configuration(args.output_dir, cfg, d)
            d.old.atomic_json(args.output_dir / "selection.json", {"config_hash": digest, **selection})
            print("Preflight PASS. Selected layers (zero-based):", selection["layers_zero_based"], flush=True)
            print("Projection conditions per model/task:", len(cfg["conditions"]), flush=True)
            print("Output:", args.output_dir, flush=True)
            if args.check_only:
                return 0
            for model in scan.MODELS:
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--fine-dir", str(args.fine_dir),
                           "--output-dir", str(args.output_dir), "--root", str(args.root), "--worker", model]
                if subprocess.run(command, check=False).returncode:
                    publish(args.output_dir, cfg, digest, bundle, baselines, scan, d, failed_model=model)
                    raise RuntimeError("Worker stopped; read its error.json; completed scores preserved")
            publish(args.output_dir, cfg, digest, bundle, baselines, scan, d)
            print("E2_PROJECTION_SCAN_COMPLETE", flush=True)
    except Exception as exc:
        d.old.atomic_json(args.output_dir / "controller_error.json", {"error": str(exc), "traceback": traceback.format_exc()})
        print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
