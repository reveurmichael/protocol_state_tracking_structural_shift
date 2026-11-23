"""Execute the frozen E2 confirmation plan; explicit --run required.

Bind runner/analyzer hashes before any confirmation input is read. Engineering
uses discovery only; both checkpoints must pass before confirmation opens.
Atomic per-input results permit exact-configuration resume. No training.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from importlib import metadata
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FREEZE = "A5_E2_freeze_confirmation.py"
ANALYZER = "A5_E2_analyze_confirmation.py"
STAGE = "E2_confirmation_execution"
DEFAULT_PLAN_HASH = "01c054c93282d32ebc6742a5bcc55e3a42b35faff7643bcc7df721b65d164aa8"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dependencies():
    freeze = load("confirm_freeze", FREEZE)
    projection, fine, scan, base, d = freeze.dependencies()
    return SimpleNamespace(freeze=freeze, projection=projection, fine=fine, scan=scan, base=base, d=d)


def read_plan(plan_dir, expected_hash, h, verify_sources=True):
    old = h.d.old
    saved = old.read_json(plan_dir / "plan.json")
    p = saved["plan"]
    if (saved.get("plan_hash") != expected_hash or old.object_hash(p) != expected_hash
            or p.get("stage") != h.freeze.STAGE or p.get("status") != "PLAN_FROZEN_RUNNER_PENDING"
            or p.get("confirmation_inference_performed") is not False
            or p.get("script_sha256") != old.sha256(HERE / FREEZE)):
        raise ValueError("Frozen plan hash or freeze implementation differs")
    for name, digest in p["helper_sha256"].items():
        if Path(name).name != name or old.sha256(HERE / name) != digest:
            raise ValueError("Frozen helper changed: " + name)
    sources = old.read_json(plan_dir / "source_manifest.json")
    if old.object_hash(sources) != p["source_manifest_hash"]:
        raise ValueError("Plan source manifest changed")
    if verify_sources:
        print("Checking frozen discovery source identities ...", flush=True)
        for path, digest in sources["files_sha256"].items():
            if old.sha256(path) != digest:
                raise ValueError("Frozen discovery source changed: " + path)
    if (p["models"] != ["seed44", "seed46"] or p["arms"] != ["lookup", "history"]
            or p["conditions"] != h.freeze.make_conditions(p["selection"], p["controls"])
            or p["sample_design"]["quartets_per_arm"] != 192
            or p["sample_design"]["inputs_per_arm"] != 768
            or p["primary_analysis"]["bootstrap"]["replicates"] != 20000):
        raise ValueError("Unsupported plan contract; no automatic substitution")
    return p


def write_once_json(path, value, old):
    if path.exists():
        if old.read_json(path) != value:
            raise ValueError("Existing bound artifact differs: " + str(path))
    else:
        old.atomic_json(path, value)


def bind_implementation(args, plan, h):
    old, base, d = h.d.old, h.base, h.d
    analyzer = load("confirm_analysis_preflight", ANALYZER)
    analyzer.self_test()
    bundle = base.check_bundle(Path(plan["data_dir"]), d)  # discovery only
    fresh = base.build_identity(SimpleNamespace(root=args.root, data_dir=Path(plan["data_dir"])), bundle, d)
    prior = plan["runtime_reference"]
    for key in ("packages", "model_path", "adapters", "small_model_files", "expected_attention_backend",
                "generation_config", "quantization", "helper_hashes"):
        if old.stable(fresh[key]) != old.stable(prior[key]):
            raise ValueError("Runtime differs from frozen plan: " + key)
    if {k: v["sha256"] for k, v in fresh["base_weights"].items()} != {k: v["sha256"] for k, v in prior["base_weights"].items()}:
        raise ValueError("Base weights differ from plan")
    cfg = {"stage": STAGE, "plan_dir": str(args.plan_dir), "plan_hash": args.expected_plan_hash,
        "plan_file_sha256": old.sha256(args.plan_dir / "plan.json"),
        "source_manifest_sha256": old.sha256(args.plan_dir / "source_manifest.json"),
        "runner_sha256": old.sha256(__file__), "analyzer_sha256": old.sha256(HERE / ANALYZER),
        "freeze_sha256": old.sha256(HERE / FREEZE), "runtime": fresh,
        "analysis_runtime": {"python": platform.python_version(), "numpy": metadata.version("numpy")},
        "conditions": plan["conditions"], "models": plan["models"], "arms": plan["arms"],
        "engineering_before_confirmation": True, "self_tests": "PASS_SYNTHETIC_ONLY",
        "confirmation_content_read_before_binding": False}
    digest = base.save_configuration(args.output_dir, cfg, d)
    receipt = {"stage": "IMPLEMENTATION_BOUND_BEFORE_CONFIRMATION", "config_hash": digest,
               "plan_hash": args.expected_plan_hash, "runner_sha256": cfg["runner_sha256"],
               "analyzer_sha256": cfg["analyzer_sha256"], "plan_file_sha256": cfg["plan_file_sha256"]}
    write_once_json(args.output_dir / "implementation_receipt.json", receipt, old)
    return cfg, digest


def bound_run(out, h, sources=True):
    old = h.d.old
    saved = old.read_json(out / "run_config.json")
    cfg, digest = saved["configuration"], saved["config_hash"]
    if (old.object_hash(cfg) != digest or cfg.get("stage") != STAGE
            or cfg.get("runner_sha256") != old.sha256(__file__)
            or cfg.get("analyzer_sha256") != old.sha256(HERE / ANALYZER)
            or cfg.get("freeze_sha256") != old.sha256(HERE / FREEZE)):
        raise ValueError("Bound execution code/configuration changed")
    receipt = old.read_json(out / "implementation_receipt.json")
    if receipt != {"stage": "IMPLEMENTATION_BOUND_BEFORE_CONFIRMATION", "config_hash": digest,
            "plan_hash": cfg["plan_hash"], "runner_sha256": cfg["runner_sha256"],
            "analyzer_sha256": cfg["analyzer_sha256"], "plan_file_sha256": cfg["plan_file_sha256"]}:
        raise ValueError("Missing or mismatched implementation receipt")
    plan_dir = Path(cfg["plan_dir"])
    if (old.sha256(plan_dir / "plan.json") != cfg["plan_file_sha256"]
            or old.sha256(plan_dir / "source_manifest.json") != cfg["source_manifest_sha256"]):
        raise ValueError("Frozen plan files changed")
    plan = read_plan(plan_dir, cfg["plan_hash"], h, verify_sources=sources)
    return cfg, digest, plan


def require_engineering(out, cfg, digest, h):
    for model in cfg["models"]:
        result = h.d.old.read_json(out / model / "engineering_complete.json")
        if (result.get("config_hash") != digest or result.get("status") != "PASS"
                or result.get("confirmation_inputs_used") is not False):
            raise ValueError("Both discovery engineering phases must pass before confirmation")
        for path, sha in result["report_sha256"].items():
            if h.d.old.sha256(path) != sha:
                raise ValueError("Engineering report changed")


def confirmation_bundle(out, cfg, digest, plan, h):
    # Critical ordering: this function's first confirmation file read occurs
    # strictly after validating the implementation receipt and both GPU checks.
    if not (out / "implementation_receipt.json").is_file():
        raise ValueError("Implementation receipt required before reading confirmation")
    require_engineering(out, cfg, digest, h)
    d, old = h.d, h.d.old
    root = Path(plan["data_dir"])
    if old.sha256(root / "design.json") != plan["data_design_sha256"] or old.sha256(root / "DATA_READY.json") != plan["data_ready_sha256"]:
        raise ValueError("Original data design/READY marker changed")
    expected = plan["confirmation_files_expected_sha256"]
    def checked(relative):
        if relative not in expected or old.sha256(root / relative) != expected[relative]:
            raise ValueError("Reserved confirmation content identity mismatch: " + relative)
        return root / relative
    rows, tokens = {}, {}
    for arm in plan["arms"]:
        prefix = "confirmation/" + arm + "/"
        manifest = old.read_json(checked(prefix + "manifest.json"))
        path = checked(prefix + "inputs.jsonl")
        token = old.read_json(checked(prefix + "tokenization.json"))
        if (manifest.get("status") != "PASS_ALL_CHECKS" or manifest.get("partition") != "confirmation"
                or manifest.get("condition") != arm or manifest.get("evaluation_role") != "RESERVED_UNTIL_SELECTION_FREEZE"
                or manifest.get("dataset_sha256") != expected[prefix + "inputs.jsonl"]
                or manifest.get("input_budget") != 1024 or manifest.get("generation_budget") != 256 or token.get("status") != "PASS"):
            raise ValueError("Confirmation manifest/token contract differs")
        data = d.prep.read_rows(path)
        check = d.prep.audit_arm(data, 192, "confirmation", arm, d.builder, d.scorer)
        if any(check[k] != manifest[k] for k in ("rows", "quartets", "pairs", "valid", "invalid")):
            raise ValueError("Confirmation counts differ")
        details = token.get("details", [])
        if len(details) != len(data) or {t["trace_id"] for t in details} != {r["trace_id"] for r in data}:
            raise ValueError("Confirmation tokenizer coverage differs")
        for t in details:
            if (t.get("failures") or not 0 < t["prompt_tokens"] <= 1024 or not 0 < t["reference_answer_tokens"] <= 256
                    or t["candidate_suffix_ids"] != {"true,": [1866, 11], "false,": [3849, 11]}):
                raise ValueError("Confirmation token budget/boundaries differ")
        families = defaultdict(set)
        for row in data:
            families[row["canonical_family_id"]].add(row["quartet_id"])
        if len(families) != 192 or any(len(q) != 1 for q in families.values()):
            raise ValueError("Independent protocol/quartet mapping differs")
        rows[arm], tokens[arm] = data, token
    history = {r["trace_id"]: r for r in rows["history"]}
    if {r["source_trace_id"] for r in rows["lookup"]} != set(history):
        raise ValueError("Confirmation history/lookup coverage differs")
    for row in rows["lookup"]:
        reference = d.lookup.make_lookup_row(history[row["source_trace_id"]], d.builder)
        reference.update(partition="confirmation", condition="lookup", split="a5_e2_confirmation")
        if row != reference:
            raise ValueError("Confirmation arm pairing mismatch")
    return {"rows": rows, "tokens": tokens}


def prepare(tokenizer, rows, tokens, h):
    inputs = [{"trace_id": r["trace_id"], "messages": r["messages"][:-1]} for r in rows]
    h.d.runtime.prepare_samples(tokenizer, inputs, 1024)
    audit = h.base.input_audit(inputs, rows, tokens, tokenizer, h.d)
    return inputs, audit


def intervention(entries, condition, h):
    if not condition["targets"]:
        h.scan.assert_scales(entries)
        return nullcontext()
    return h.projection.scaled_projections(entries,
        [(t["layer"], t["projection"]) for t in condition["targets"]], condition["scale_factor"], h.scan)


def identity(digest, model, arm, condition):
    return {"config_hash": digest, "partition": "confirmation", "model_id": model, "arm": arm, "condition": condition}


def saved_results(folder, rows, ident, h):
    found = {}
    expected = {f"{i:04d}.json" for i in range(len(rows))}
    if (folder / "samples").exists() and {p.name for p in (folder / "samples").glob("*.json")} - expected:
        raise ValueError("Unexpected result files")
    for i, row in enumerate(rows):
        path = folder / "samples" / f"{i:04d}.json"
        if path.exists():
            value = h.d.old.read_json(path)
            if value.get("identity") != ident or value.get("trace_id") != row["trace_id"]:
                raise ValueError("Saved condition/trace identity mismatch")
            h.base.validate_result(value["result"], row, h.d)
            found[row["trace_id"]] = value["result"]
    return found


def equal_full(reference, current, h):
    if not h.d.runtime.compare_runs(reference, current)["pass"]:
        return False
    return all(reference[t]["raw_prediction"] == v["raw_prediction"] and h.scan.scores_equal(reference[t], v, h.d)
               for t, v in current.items())


@contextmanager
def observed_scaling(entries, condition):
    targets = {(t["layer"], t["projection"]) for t in condition["targets"]}
    report, handles = {}, []
    try:
        for entry in entries:
            if (entry["layer"], entry["projection"]) not in targets:
                continue
            report[entry["name"]] = {"full_sequence_calls": 0, "cached_single_token_calls": 0}
            def check(module, args, e=entry):
                if module.scaling[e["adapter"]] != e["original_scale"] * condition["scale_factor"]:
                    raise RuntimeError("Intervention scale changed during forward/generation")
                if not args or args[0].ndim != 3:
                    raise RuntimeError("Unexpected projection input shape")
                key = "cached_single_token_calls" if args[0].shape[-2] == 1 else "full_sequence_calls"
                report[e["name"]][key] += 1
            handles.append(entry["module"].register_forward_pre_hook(check))
        yield report
    finally:
        for handle in handles:
            handle.remove()


def load_model(runtime, model_id, folder, h):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel, LoraConfig
    h.d.runtime.torch = torch
    if {n: metadata.version(n) for n in runtime["packages"]} != runtime["packages"]:
        raise ValueError("Runtime packages changed")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    h.d.old.atomic_json(folder / "cuda_check.json", h.d.old.initialize_cuda(torch))
    torch.manual_seed(0)
    path = Path(runtime["model_path"])
    for name, expected in runtime["base_weights"].items():
        stat = (path / name).stat()
        if stat.st_size != expected["bytes"] or stat.st_mtime_ns != expected["mtime_ns"]:
            raise ValueError("Base weights changed after controller preflight")
    for name, expected_hash in runtime["small_model_files"].items():
        if h.d.old.sha256(path / name) != expected_hash:
            raise ValueError("Tokenizer/config changed")
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
        quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
    if (getattr(model.config, "_attn_implementation", None) != runtime["expected_attention_backend"]
            or h.d.old.stable(model.generation_config.to_dict()) != h.d.old.stable(runtime["generation_config"])):
        raise ValueError("Attention/generation backend differs")
    adapter = runtime["adapters"][model_id]
    adapter_dir = Path(adapter["path"])
    for filename, key in (("adapter_model.safetensors", "weight_sha256"), ("adapter_config.json", "config_sha256")):
        if h.d.old.sha256(adapter_dir / filename) != adapter[key]:
            raise ValueError("Adapter changed")
    config = h.d.old.read_json(adapter_dir / "adapter_config.json")
    known = {f.name for f in fields(LoraConfig)}
    extra = {k: v for k, v in config.items() if k not in known}
    if any(not (v is None or v is False or v == {} or v == []) for v in extra.values()):
        raise ValueError("Unsupported active LoRA options")
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    entries = h.scan.inventory(model)
    h.d.old.atomic_json(folder / "module_inventory.json", [{k: v for k, v in e.items() if k != "module"} for e in entries])
    device = model.get_input_embeddings().weight.device
    return model, tokenizer, entries, device, torch


def engineering(model_id, out, cfg, digest, plan, model, tokenizer, entries, device, torch, h):
    d, old = h.d, h.d.old
    source_cfg = old.read_json(Path(plan["projection_run"]) / "run_config.json")
    pc = source_cfg["configuration"]
    _, discovery, baselines, _ = h.scan.read_baseline(Path(pc["baseline_dir"]), h.base, d)
    reports = {}
    for arm in cfg["arms"]:
        all_rows = discovery["rows"][arm]
        gid = min(r["quartet_id"] for r in all_rows)
        rows = [r for r in all_rows if r["quartet_id"] == gid]
        inputs, _ = prepare(tokenizer, rows, discovery["tokens"][arm], h)
        clean_source = {r["trace_id"]: baselines[model_id][arm][r["trace_id"]] for r in rows}
        report = {"config_hash": digest, "arm": arm, "scope": "Fixed first-ID discovery quartet, no confirmation inputs",
                  "conditions": {}, "status": "INCOMPLETE"}
        path = out / model_id / (arm + "_confirmation_engineering.json")
        def run():
            values = {}
            for row, item in zip(rows, inputs):
                value = d.runtime.evaluate_sample(model, tokenizer, item, device, 256, probe=None)
                h.base.validate_result(value, row, d)
                candidate = h.scan.score_candidates(model, item, device, torch)
                if not h.scan.scores_equal(value, candidate, d):
                    raise ValueError("Candidate-only and full scorer disagree")
                values[row["trace_id"]] = value
            return values
        clean = run()
        if not equal_full(clean_source, clean, h):
            raise ValueError("Discovery clean does not reproduce frozen native baseline")
        target_name = plan["selection"]["component"]
        target_ident = {"config_hash": source_cfg["config_hash"], "model_id": model_id, "arm": arm,
                        "block": target_name, "scale": 0.0}
        source_values = h.scan.read_saved(Path(plan["projection_run"]) / model_id / arm / target_name / "samples",
                                         all_rows, target_ident, d)
        for condition in plan["conditions"]:
            if condition["targets"]:
                with h.projection.scaled_projections(entries, [(t["layer"], t["projection"]) for t in condition["targets"]], 1.0, h.scan):
                    if not equal_full(clean, run(), h):
                        raise ValueError("Native no-op failed")
                class ExpectedInterruption(Exception): pass
                try:
                    with intervention(entries, condition, h):
                        raise ExpectedInterruption()
                except ExpectedInterruption:
                    pass
                h.scan.assert_scales(entries)
            with intervention(entries, condition, h):
                with observed_scaling(entries, condition) as calls:
                    first = run()
                second = run()  # observer removed; exact native/candidate parity
                if not equal_full(first, second, h):
                    raise ValueError("Observer no-op or condition repeat failed")
            if condition["name"] == "target_off" and any(not h.scan.scores_equal(source_values[t], v, d) for t, v in first.items()):
                raise ValueError("Target candidate scores differ from discovery projection scan")
            if any(v["full_sequence_calls"] <= 0 or v["cached_single_token_calls"] <= 0 for v in calls.values()):
                raise ValueError("Projection not observed during both full sequence and cached generation")
            if not equal_full(clean, run(), h):
                raise ValueError("Native/candidate restoration failed")
            report["conditions"][condition["name"]] = {"results": first, "observer_calls": calls,
                "repeat_matches": True, "restoration_matches": True}
            old.atomic_json(path, report)
            print(f"[{model_id}/{arm}] engineering {condition['name']}: PASS", flush=True)
        report["status"] = "PASS"
        old.atomic_json(path, report)
        reports[str(path)] = old.sha256(path)
    h.scan.assert_scales(entries)
    old.atomic_json(out / model_id / "engineering_complete.json", {"config_hash": digest, "status": "PASS",
        "confirmation_inputs_used": False, "report_sha256": reports})
    print(f"[{model_id}] DISCOVERY_ENGINEERING_PASS", flush=True)


def metrics(rows, results, h):
    m = h.d.old.aggregate_results(rows, results, h.d.scorer)
    m.update(partition="confirmation", scope="Frozen condition; no interim inferential analysis")
    return m


def confirm_model(model_id, out, cfg, digest, plan, model, tokenizer, entries, device, torch, h):
    old, d = h.d.old, h.d
    bundle = confirmation_bundle(out, cfg, digest, plan, h)
    manifest = {}
    for arm in plan["arms"]:
        rows = bundle["rows"][arm]
        inputs, audit = prepare(tokenizer, rows, bundle["tokens"][arm], h)
        audit_path = out / model_id / arm / "input_audit.json"
        write_once_json(audit_path, audit, old)
        manifest[str(audit_path)] = old.sha256(audit_path)
        for condition in plan["conditions"]:
            name = condition["name"]
            folder = out / model_id / arm / name
            ident = identity(digest, model_id, arm, name)
            results = saved_results(folder, rows, ident, h)
            print(f"[{model_id}/{arm}/{name}] saved={len(results)}/{len(rows)}", flush=True)
            clean_probe = d.runtime.evaluate_sample(model, tokenizer, inputs[0], device, 256, probe=None)
            h.base.validate_result(clean_probe, rows[0], d)
            if name != "clean":
                reference_clean = saved_results(out / model_id / arm / "clean", rows, identity(digest, model_id, arm, "clean"), h)
                if len(reference_clean) != len(rows) or not equal_full({rows[0]["trace_id"]: reference_clean[rows[0]["trace_id"]]}, {rows[0]["trace_id"]: clean_probe}, h):
                    raise ValueError("Clean condition incomplete or native drift between conditions")
            with intervention(entries, condition, h):
                if results:
                    index = next(i for i, r in enumerate(rows) if r["trace_id"] in results)
                    now = d.runtime.evaluate_sample(model, tokenizer, inputs[index], device, 256, probe=None)
                    if not equal_full({rows[index]["trace_id"]: results[rows[index]["trace_id"]]}, {rows[index]["trace_id"]: now}, h):
                        raise ValueError("Saved native/candidate result changed on resume")
                for i, (row, item) in enumerate(zip(rows, inputs)):
                    tid = row["trace_id"]
                    if tid in results:
                        continue
                    value = d.runtime.evaluate_sample(model, tokenizer, item, device, 256, probe=None)
                    h.base.validate_result(value, row, d)
                    old.atomic_json(folder / "samples" / f"{i:04d}.json", {"identity": ident, "trace_id": tid, "result": value})
                    results[tid] = value
                    if len(results) % 16 == 0 or len(results) == 1:
                        print(f"[{model_id}/{arm}/{name}] {len(results)}/{len(rows)} tokens={value['generated_token_count']} seconds={value['seconds']:.1f}", flush=True)
                        old.atomic_json(out / "progress.json", {**ident, "completed": len(results), "total": len(rows)})
            after = d.runtime.evaluate_sample(model, tokenizer, inputs[0], device, 256, probe=None)
            if not equal_full({rows[0]["trace_id"]: clean_probe}, {rows[0]["trace_id"]: after}, h):
                raise ValueError("Condition restoration failed")
            m = metrics(rows, results, h)
            old.atomic_json(folder / "metrics.json", m)
            for path in [folder / "metrics.json"] + sorted((folder / "samples").glob("*.json")):
                manifest[str(path)] = old.sha256(path)
            old.atomic_json(folder / "complete.json", {"identity": ident, "rows": len(rows), "restoration_pass": True})
            manifest[str(folder / "complete.json")] = old.sha256(folder / "complete.json")
            print(f"[{model_id}/{arm}/{name}] COMPLETE", flush=True)
    h.scan.assert_scales(entries)
    adapter = cfg["runtime"]["adapters"][model_id]
    if old.sha256(Path(adapter["path"]) / "adapter_model.safetensors") != adapter["weight_sha256"]:
        raise ValueError("Adapter file changed")
    old.atomic_json(out / model_id / "confirmation_complete.json", {"config_hash": digest, "model_id": model_id,
        "status": "COMPLETE", "samples": 9216, "all_scalings_restored": True, "adapter_unchanged": True,
        "files_sha256": manifest, "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 1024**3})


def worker(args, h):
    cfg, digest, plan = bound_run(args.output_dir, h)
    folder = args.output_dir / args.worker
    folder.mkdir(parents=True, exist_ok=True)
    with h.d.old.process_lock(args.output_dir / "gpu_worker.lock"):
        model, tokenizer, entries, device, torch = load_model(cfg["runtime"], args.worker, folder, h)
        if args.phase == "engineering":
            engineering(args.worker, args.output_dir, cfg, digest, plan, model, tokenizer, entries, device, torch, h)
        else:
            confirm_model(args.worker, args.output_dir, cfg, digest, plan, model, tokenizer, entries, device, torch, h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--expected-plan-hash", default=DEFAULT_PLAN_HASH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Explicitly run engineering, full confirmation and final analysis")
    modes.add_argument("--engineering-only", action="store_true", help="Both discovery GPU checks; no confirmation reads")
    parser.add_argument("--worker", choices=("seed44", "seed46"), help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("engineering", "confirmation"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.plan_dir, args.root = args.plan_dir.resolve(), args.root.resolve()
    args.output_dir = (args.output_dir or args.plan_dir.with_name(args.plan_dir.name + "_run_v1")).resolve()
    h = dependencies()
    if args.output_dir == args.plan_dir or args.output_dir.is_relative_to(args.plan_dir):
        raise ValueError("Execution output must be separate from frozen plan")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.worker:
            if not args.phase:
                raise ValueError("Worker phase required")
            worker(args, h)
            return 0
        with h.d.old.process_lock(args.output_dir / "controller.lock"):
            plan = read_plan(args.plan_dir, args.expected_plan_hash, h)
            for path in (plan["data_dir"], plan["projection_run"]):
                if args.output_dir == Path(path) or args.output_dir.is_relative_to(Path(path)):
                    raise ValueError("Execution directory overlaps frozen source")
            cfg, digest = bind_implementation(args, plan, h)
            print("IMPLEMENTATION_BOUND; plan_hash=" + cfg["plan_hash"], flush=True)
            if not args.run and not args.engineering_only:
                print("CPU binding complete. No confirmation input read and no GPU inference.", flush=True)
                return 0
            h.d.old.atomic_json(args.output_dir / "execution_status.json", {"config_hash": digest, "status": "RUNNING"})
            for phase in ("engineering", "confirmation"):
                if phase == "confirmation" and args.engineering_only:
                    print("BOTH_ENGINEERING_PASS; confirmation remains unopened.", flush=True)
                    return 0
                for model in plan["models"]:
                    print(f"=== {phase}: {model} ===", flush=True)
                    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--plan-dir", str(args.plan_dir),
                           "--expected-plan-hash", args.expected_plan_hash, "--output-dir", str(args.output_dir),
                           "--root", str(args.root), "--worker", model, "--phase", phase]
                    if subprocess.run(cmd, check=False).returncode:
                        raise RuntimeError(f"Worker {phase}/{model} stopped; completed samples preserved")
            h.d.old.atomic_json(args.output_dir / "execution_status.json", {"config_hash": digest, "status": "INFERENCE_COMPLETE"})
            command = [sys.executable, "-u", str(HERE / ANALYZER), "--run-dir", str(args.output_dir)]
            if subprocess.run(command, check=False).returncode:
                raise RuntimeError("Inference finished but analysis failed; no need to repeat inference")
            print("E2_CONFIRMATION_COMPLETE", flush=True)
    except Exception as exc:
        location = args.output_dir / args.worker if args.worker else args.output_dir
        h.d.old.atomic_json(location / "error.json", {"phase": args.phase, "error": str(exc), "traceback": traceback.format_exc()})
        if not args.worker:
            state_path = args.output_dir / "execution_status.json"
            previous = h.d.old.read_json(state_path) if state_path.exists() else {}
            if previous.get("status") == "INFERENCE_COMPLETE":
                h.d.old.atomic_json(state_path, {**previous, "analysis_error": str(exc)})
            else:
                h.d.old.atomic_json(state_path, {"status": "FAILED", "error": str(exc)})
        print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
