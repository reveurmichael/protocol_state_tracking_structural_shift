"""Run A5 pilot behavior checks (v2: explicit CUDA initialization): base plus five adapters, serial subprocesses.

Requires A5_E0_3_runtime_check_v2.py and A5_E0_2b_score_audit.py next to this
file. Reuses their server-validated candidate scoring / native generation and
audited strict scorer. No hooks, training, adapter merge or package changes.

Each completed sample is atomically saved. Re-running the identical command
resumes after validating dataset, dependencies, configuration and identities.
Different settings require a new output directory. Only messages[:-1] enter
the model; no labels, protocol metadata or reference fields are forced.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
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
import tempfile
import time
import traceback

MODEL_IDS = ("base", "seed42", "seed43", "seed44", "seed45", "seed46")
RUNTIME_FILE = "A5_E0_3_runtime_check_v2.py"
SCORER_FILE = "A5_E0_2b_score_audit.py"
SCORER_HASH = "d162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060"


def stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_hash(obj):
    return hashlib.sha256(stable(obj).encode("utf-8")).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".pending_", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(temp_name, path)


def load_helper(name, filename):
    path = Path(__file__).parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def process_lock(path):
    # Advisory locks are released by the OS after a crash. Never delete locks
    # based solely on PID strings. The separate worker lock covers an orphan
    # GPU worker if its controller is interrupted.
    if os.name != "posix":
        raise RuntimeError("GPU runner is for the Linux server; local --self-test is supported")
    import fcntl
    with Path(path).open("a+", encoding="utf-8") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this run directory; do not launch twice") from exc
        try:
            f.seek(0); f.truncate(); f.write(str(os.getpid())); f.flush()
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_pilot(folder, scorer):
    manifest = read_json(folder / "manifest.json")
    if manifest.get("status") != "PASS_ALL_CHECKS":
        raise ValueError("Pilot is not PASS_ALL_CHECKS; draft inputs cannot be evaluated")
    path = folder / "pilot.jsonl"
    if sha256(path) != manifest["dataset_sha256"]:
        raise ValueError("pilot.jsonl differs from its validated manifest")
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != 96 or len({r["trace_id"] for r in rows}) != 96:
        raise ValueError("Expected 96 uniquely identified inputs")
    pairs, quartets = defaultdict(list), defaultdict(list)
    for row in rows:
        msgs = row["messages"]
        if [x["role"] for x in msgs] != ["system", "user", "assistant"]:
            raise ValueError("Unexpected message roles")
        if stable(json.loads(msgs[-1]["content"])) != stable(row["label"]):
            raise ValueError("Reference label mismatch")
        if not scorer.typed_schema(row["label"]) or scorer.consistency_errors(row["label"]):
            raise ValueError("Reference schema/consistency failure")
        pairs[row["pair_id"]].append(row)
        quartets[row["quartet_id"]].append(row)
    if len(pairs) != 48 or len(quartets) != 24:
        raise ValueError("Expected 48 explicit pairs and 24 quartets")
    for group in pairs.values():
        if len(group) != 2 or {r["label"]["is_valid"] for r in group} != {True, False}:
            raise ValueError("Invalid explicit pair")
    for group in quartets.values():
        cells = {(r["rule_condition"], r["history_condition"]): r for r in group}
        if len(group) != 4 or set(cells) != {("A", "h0"), ("A", "h1"), ("B", "h0"), ("B", "h1")}:
            raise ValueError("Invalid quartet")
        if len({r["critical_step"] for r in group}) != 1:
            raise ValueError("Quartet mixes critical positions")
        for (rule, history), row in cells.items():
            if row["label"]["is_valid"] != ((rule == "A") == (history == "h0")):
                raise ValueError("Quartet truth table mismatch")
    return manifest, rows


def semantic_fields(row, raw, scorer):
    """Predeclared compatibility scoring, separate from strict native schema.

    Validity: is_valid/valid booleans, conflicting aliases are unscorable.
    Records: state_changes, else trajectory/state_trajectory including initial
    state and every event. No sorting, clipping, inferring first-invalid-step,
    reconstruction from current_state, or repairing missing state transitions.
    """
    syntax, pred, duplicate_keys, _ = scorer.strict_load(raw)
    if not syntax or not isinstance(pred, dict) or duplicate_keys:
        pred = {}
    validity_keys = [k for k in ("is_valid", "valid") if k in pred]
    guess = None
    ambiguous_validity = False
    if validity_keys:
        vals = [pred[k] for k in validity_keys]
        if all(type(x) is bool for x in vals) and len(set(vals)) == 1:
            guess = vals[0]
        else:
            ambiguous_validity = True
    records, source = None, "missing"
    if "state_changes" in pred:
        if scorer.records_typed(pred["state_changes"]):
            records, source = pred["state_changes"], "state_changes"
        else:
            source = "malformed_state_changes"
    else:
        keys = [k for k in ("trajectory", "state_trajectory") if k in pred]
        if keys:
            vals = [pred[k] for k in keys]
            valid_lists = all(isinstance(v, list) and len(v) >= 1 and
                              all(isinstance(s, str) and bool(s) for s in v) for v in vals)
            if valid_lists and all(v == vals[0] for v in vals) and vals[0][0] == row["protocol"]["initial_state"]:
                trajectory = vals[0]
                records = [{"step": i, "from": trajectory[i-1], "to": trajectory[i]} for i in range(1, len(trajectory))]
                source = "+".join(keys)
            else:
                source = "unusable_or_conflicting_trajectory"
    gold = row["label"]
    validity_ok = guess is not None and guess == gold["is_valid"]
    records_ok = records is not None and records == gold["state_changes"]
    return {"prediction_is_valid": guess, "validity_correct": validity_ok,
            "records_correct": records_ok, "joint_correct": validity_ok and records_ok,
            "validity_unscored": guess is None, "ambiguous_validity_aliases": ambiguous_validity,
            "records_unusable": records is None, "record_source": source,
            "false_rejection": gold["is_valid"] and guess is False,
            "false_acceptance": not gold["is_valid"] and guess is True}


def aggregate_results(rows, results, scorer):
    if set(results) != {r["trace_id"] for r in rows}:
        raise ValueError("Incomplete result coverage: refusing to publish full pilot metrics")
    n = len(rows)
    strict, semantic = {}, {}
    for row in rows:
        tid = row["trace_id"]
        value = results[tid]
        if not all(math.isfinite(value[k]) for k in ("logp_true", "logp_false", "margin")):
            raise ValueError("Nonfinite score; do not drop the input")
        if not math.isclose(value["margin"], value["logp_true"] - value["logp_false"], abs_tol=1e-6):
            raise ValueError("Saved margin disagrees with candidate scores")
        strict[tid] = scorer.score_one(row["label"], value["raw_prediction"])
        semantic[tid] = semantic_fields(row, value["raw_prediction"], scorer)
    golds = {r["trace_id"]: r["label"] for r in rows}
    pairs, groups = defaultdict(list), defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row["trace_id"])
        groups[row["quartet_id"]].append(row)
    strict_metrics = scorer.aggregate(golds, strict, pairs)
    quartet_results = []
    diagnostic_correct = 0
    ties = 0
    for group_id, group in groups.items():
        cells = {(r["rule_condition"], r["history_condition"]): results[r["trace_id"]]["margin"] for r in group}
        d = ((cells[("A", "h0")] - cells[("A", "h1")]) + (cells[("B", "h1")] - cells[("B", "h0")])) / 2
        b = statistics.mean(cells.values())
        correctness = []
        for row in group:
            margin = results[row["trace_id"]]["margin"]
            ties += int(margin == 0)
            correct = (margin > 0 and row["label"]["is_valid"]) or (margin < 0 and not row["label"]["is_valid"])
            correctness.append(bool(correct)); diagnostic_correct += int(correct)
        quartet_results.append({"quartet_id": group_id, "canonical_family_id": group[0]["canonical_family_id"],
                                "critical_step": group[0]["critical_step"], "D": d, "B": b,
                                "diagnostic_all_four_correct": all(correctness),
                                "native_strict_all_four_correct": all(strict[r["trace_id"]]["complete_correct"] for r in group),
                                "native_semantic_validity_all_four_correct": all(semantic[r["trace_id"]]["validity_correct"] for r in group),
                                "cell_margins": {rule + "_" + hist: value for (rule, hist), value in cells.items()}})
    nv = sum(r["label"]["is_valid"] for r in rows); ni = n - nv
    sem_counts = {k: sum(int(v[k]) for v in semantic.values()) for k in (
        "validity_correct", "records_correct", "joint_correct", "false_rejection", "false_acceptance",
        "validity_unscored", "records_unusable", "ambiguous_validity_aliases")}
    sem_rates = {"validity_accuracy_all": sem_counts["validity_correct"] / n,
                 "state_record_accuracy_all": sem_counts["records_correct"] / n,
                 "joint_accuracy_all": sem_counts["joint_correct"] / n,
                 "false_rejection_rate": sem_counts["false_rejection"] / nv if nv else None,
                 "false_acceptance_rate": sem_counts["false_acceptance"] / ni if ni else None,
                 "counts": sem_counts, "record_sources": dict(Counter(v["record_source"] for v in semantic.values()))}
    diagnostic = {"count": n, "quartets": len(quartet_results),
                  "D_mean": statistics.mean(q["D"] for q in quartet_results),
                  "B_mean": statistics.mean(q["B"] for q in quartet_results),
                  "D_protocol_sample_sd": statistics.stdev(q["D"] for q in quartet_results) if len(quartet_results) > 1 else None,
                  "B_protocol_sample_sd": statistics.stdev(q["B"] for q in quartet_results) if len(quartet_results) > 1 else None,
                  "classification_accuracy": diagnostic_correct / n,
                  "four_cell_accuracy": sum(q["diagnostic_all_four_correct"] for q in quartet_results) / len(quartet_results),
                  "exact_zero_margin_count": ties,
                  "margin_units": "natural-log probability difference for full true,/false, continuations; no length normalization"}
    by_step = {}
    for step in sorted({q["critical_step"] for q in quartet_results}):
        subset = [q for q in quartet_results if q["critical_step"] == step]
        by_step[str(step)] = {"quartets": len(subset), "D_mean": statistics.mean(q["D"] for q in subset),
                              "B_mean": statistics.mean(q["B"] for q in subset),
                              "diagnostic_four_cell_accuracy": sum(q["diagnostic_all_four_correct"] for q in subset) / len(subset)}
    return {"strict_native": strict_metrics, "semantic_native": sem_rates, "diagnostic": diagnostic,
            "quartets": quartet_results, "position_slices_descriptive_only": by_step,
            "timing": {"sample_seconds_mean": statistics.mean(v["seconds"] for v in results.values()),
                       "sample_seconds_total": sum(v["seconds"] for v in results.values())},
            "generation_limit_hits": sum(v["hit_max_new_tokens"] for v in results.values()),
            "per_input_scoring": {tid: {"strict": strict[tid], "semantic": semantic[tid]} for tid in results}}


def load_completed(model_dir, rows, config_hash, model_id):
    result = {}
    for i, row in enumerate(rows):
        path = model_dir / "samples" / f"{i:04d}.json"
        if not path.is_file():
            continue
        item = read_json(path)
        if item.get("config_hash") != config_hash or item.get("model_id") != model_id or item.get("trace_id") != row["trace_id"]:
            raise ValueError("Saved sample identity/configuration mismatch: " + str(path))
        result[row["trace_id"]] = item["result"]
    return result


def build_identity(args, manifest, rows):
    binding = manifest.get("e0_binding")
    if not isinstance(binding, dict):
        raise ValueError("Pilot must be bound to the completed E0.3 report")
    e0_path = Path(binding["path"])
    if sha256(e0_path) != binding["sha256"]:
        raise ValueError("E0 report differs from pilot binding")
    e0 = read_json(e0_path)
    if e0.get("overall_status") != "PASS_FOR_THIS_ENGINEERING_SCOPE":
        raise ValueError("E0 engineering check did not pass")
    helper = Path(__file__).parent / RUNTIME_FILE
    if sha256(helper) != e0["script_sha256"]:
        raise ValueError("Runtime helper differs from the script verified by E0.3; upload the tested v2 file")
    scorer = Path(__file__).parent / SCORER_FILE
    if sha256(scorer) != SCORER_HASH:
        raise ValueError("Scorer helper hash differs from audited version; do not silently use a changed scorer")
    model_path = Path(e0["configuration"]["model"])
    packages = {name: metadata.version(name) for name in e0["packages"]}
    if packages != e0["packages"]:
        raise ValueError("Package versions changed since E0.3; preserve environment or recheck E0")
    small_files = {}
    for name, expected in e0["tokenizer_files"].items():
        actual = sha256(model_path / name)
        if actual != expected:
            raise ValueError("Model/tokenizer configuration changed: " + name)
        small_files[name] = actual
    weights = {}
    for i, (name, expected) in enumerate(e0["base_weight_hashes"].items(), 1):
        print(f"Checking base weight identity {i}/{len(e0['base_weight_hashes'])}: {name}", flush=True)
        p = model_path / name
        actual = sha256(p)
        if actual != expected["sha256"]:
            raise ValueError("Base weight changed since E0: " + name)
        weights[name] = {"sha256": actual, "bytes": p.stat().st_size,
                         "mtime_ns": p.stat().st_mtime_ns}
    adapters = {}
    for model_id in args.models:
        if model_id == "base":
            continue
        folder = args.root / "outputs" / ("qwen3_compact_" + model_id)
        adapters[model_id] = {"path": str(folder),
                              "weight_sha256": sha256(folder / "adapter_model.safetensors"),
                              "config_sha256": sha256(folder / "adapter_config.json")}
        if model_id == "seed44" and adapters[model_id]["weight_sha256"] != e0["adapter_weight_sha256_before"]:
            raise ValueError("seed44 adapter differs from E0")
    if manifest.get("input_budget") != 1024 or manifest.get("generation_budget") != 256:
        raise ValueError("Pilot budgets differ from the E0-validated 1024/256 settings")
    return {"script_sha256": sha256(__file__), "runtime_sha256": sha256(helper), "scorer_sha256": sha256(scorer),
            "pilot_dir": str(args.pilot_dir.resolve()), "pilot_sha256": manifest["dataset_sha256"],
            "pilot_manifest_sha256": sha256(args.pilot_dir / "manifest.json"),
            "model_path": str(model_path), "base_weights": weights, "small_model_files": small_files,
            "adapters": adapters, "models": args.models, "packages": packages,
            "expected_attention_backend": e0["attention_backend"],
            "quantization": e0["quantization"], "generation_config": e0["generation_config"],
            "max_length": 1024, "max_new_tokens": 256, "do_sample": False,
            "seed_for_runtime": 0, "e0_report_sha256": binding["sha256"],
            "samples": len(rows), "no_hooks": True,
            "score_policy": {"strict_native": "audited compact_delta schema and all-input denominators",
                             "semantic_native": "fixed is_valid/valid and state_changes/trajectory/state_trajectory mapping; no repair or first-error inference",
                             "diagnostic": "forced public format prefix only; full candidate continuation log probability; ties count incorrect",
                             "statistics": "descriptive pilot only; no confirmatory p-values or discovery selection"}}


def initialize_cuda(torch_api):
    """Initialize allocator state before resetting memory statistics.

    cuda.is_available() alone is not the allocator initialization contract.
    A tiny real-device operation additionally verifies that computation works.
    """
    if not torch_api.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    initialized_before = torch_api.cuda.is_initialized()
    torch_api.cuda.init()
    count = torch_api.cuda.device_count()
    if count < 1:
        raise RuntimeError("No visible CUDA device after initialization")
    torch_api.cuda.set_device(0)
    properties = torch_api.cuda.get_device_properties(0)
    probe = torch_api.arange(4, dtype=torch_api.float32, device="cuda:0")
    actual = float(probe.sum().item())
    del probe
    torch_api.cuda.synchronize(0)
    if actual != 6.0:
        raise RuntimeError(f"CUDA arithmetic sanity check failed: expected 6.0, got {actual}")
    torch_api.cuda.reset_peak_memory_stats(0)
    return {"status": "PASS", "initialized_before": initialized_before,
            "visible_device_count": count, "logical_device": "cuda:0",
            "name": properties.name, "total_memory_bytes": properties.total_memory,
            "torch_cuda_runtime": torch_api.version.cuda, "arithmetic_sum": actual,
            "memory_statistics_reset": True}


def worker(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel, LoraConfig
    scorer = load_helper("a5_scorer", SCORER_FILE)
    runtime = load_helper("a5_runtime", RUNTIME_FILE)
    runtime.torch = torch
    saved = read_json(args.output_dir / "run_config.json")
    config, config_hash = saved["configuration"], saved["config_hash"]
    if object_hash(config) != config_hash or config["script_sha256"] != sha256(__file__):
        raise ValueError("Controller configuration/script hash mismatch")
    if {name: metadata.version(name) for name in config["packages"]} != config["packages"]:
        raise ValueError("Package environment changed after controller preflight")
    _, rows = load_pilot(Path(config["pilot_dir"]), scorer)
    model_id = args.worker
    model_dir = args.output_dir / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    with process_lock(args.output_dir / "gpu_worker.lock"):
        for file, key in ((RUNTIME_FILE, "runtime_sha256"), (SCORER_FILE, "scorer_sha256")):
            if sha256(Path(__file__).parent / file) != config[key]:
                raise ValueError("Helper changed during evaluation")
        completed = load_completed(model_dir, rows, config_hash, model_id)
        if len(completed) == len(rows):
            metrics = aggregate_results(rows, completed, scorer)
            previous = model_dir / "metrics.json"
            if previous.is_file():
                old_runtime = read_json(previous).get("runtime")
                if old_runtime:
                    metrics["runtime"] = old_runtime
            atomic_json(model_dir / "metrics.json", metrics)
            print(f"[{model_id}] all {len(rows)} samples already saved; metrics regenerated", flush=True)
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        print(f"[{model_id}] initializing CUDA and checking device arithmetic ...", flush=True)
        cuda_check = initialize_cuda(torch)
        atomic_json(model_dir / "cuda_check.json", cuda_check)
        print(f"[{model_id}] CUDA PASS: {cuda_check['name']} on cuda:0", flush=True)
        torch.manual_seed(0)
        path = Path(config["model_path"])
        for name, expected in config["base_weights"].items():
            stat = (path / name).stat()
            if stat.st_size != expected["bytes"] or stat.st_mtime_ns != expected["mtime_ns"]:
                raise ValueError("Base shard changed after controller hashed it: " + name)
        for name, expected in config["small_model_files"].items():
            if sha256(path / name) != expected:
                raise ValueError("Model/tokenizer configuration changed during run")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        inputs = [{"trace_id": r["trace_id"], "messages": r["messages"][:-1]} for r in rows]
        runtime.prepare_samples(tokenizer, inputs, config["max_length"])
        # No row metadata/labels enter inputs. Save actual prompt hashes and token counts.
        input_audit = [{"trace_id": r["trace_id"], "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest(),
                        "native_tokens": len(r["native_ids"]), "diagnostic_prefix_tokens": len(r["diagnostic_prefix_ids"]),
                        "candidate_suffix_ids": {k: v["suffix_ids"] for k, v in r["candidates"].items()}} for r in inputs]
        atomic_json(model_dir / "input_audit.json", input_audit)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        print(f"[{model_id}] loading one 4-bit model; saved={len(completed)}/{len(rows)}", flush=True)
        load_start = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                                                    quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
        actual_backend = getattr(model.config, "_attn_implementation", None)
        if actual_backend != config["expected_attention_backend"]:
            raise ValueError("Attention backend differs from E0")
        if stable(model.generation_config.to_dict()) != stable(config["generation_config"]):
            raise ValueError("Generation configuration differs from E0")
        worker_run = {"model_id": model_id, "config_hash": config_hash, "backend": actual_backend,
                      "quantization": quant.to_dict(), "device": torch.cuda.get_device_name(0),
                      "generation_config": model.generation_config.to_dict()}
        if model_id != "base":
            item = config["adapters"][model_id]
            folder = Path(item["path"])
            if sha256(folder / "adapter_model.safetensors") != item["weight_sha256"] or sha256(folder / "adapter_config.json") != item["config_sha256"]:
                raise ValueError("Adapter identity changed during run")
            cfg = read_json(folder / "adapter_config.json")
            known = {f.name for f in fields(LoraConfig)}
            unsupported = {k: v for k, v in cfg.items() if k not in known}
            worker_run["unsupported_adapter_fields"] = unsupported
            if any(not (v is None or v is False or v == {} or v == []) for v in unsupported.values()):
                raise ValueError("Unsupported nonempty adapter options; recheck before evaluation")
            model = PeftModel.from_pretrained(model, str(folder), is_trainable=False)
            state = runtime.adapter_status(model)
            if not state["all_enabled"] or not state["all_unmerged"]:
                raise RuntimeError("Adapter is not enabled and unmerged")
            worker_run["adapter_layer_count"] = state["count"]
        model.eval(); model.config.use_cache = True
        device = model.get_input_embeddings().weight.device
        worker_run["load_seconds"] = time.perf_counter() - load_start
        atomic_json(model_dir / "runtime.json", worker_run)
        started = time.perf_counter()
        for index, (row, prepared) in enumerate(zip(rows, inputs)):
            tid = row["trace_id"]
            if tid in completed:
                continue
            # No probe supplied: no hooks are registered by the reused function.
            value = runtime.evaluate_sample(model, tokenizer, prepared, device, config["max_new_tokens"], probe=None)
            saved_row = {"model_id": model_id, "config_hash": config_hash,
                         "trace_id": tid, "quartet_id": row["quartet_id"], "pair_id": row["pair_id"],
                         "result": value}
            atomic_json(model_dir / "samples" / f"{index:04d}.json", saved_row)
            completed[tid] = value
            progress = {"model_id": model_id, "completed": len(completed), "total": len(rows),
                        "last_trace_id": tid, "latest_sample_seconds": value["seconds"],
                        "worker_seconds": time.perf_counter() - started}
            atomic_json(model_dir / "progress.json", progress)
            print(f"[{model_id}] {len(completed)}/{len(rows)} tokens={value['generated_token_count']} seconds={value['seconds']:.1f}", flush=True)
        metrics = aggregate_results(rows, completed, scorer)
        metrics["runtime"] = {"peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 1024**3,
                              "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 1024**3,
                              "this_worker_seconds": time.perf_counter() - started,
                              "note": "After a resume, this-worker duration covers only newly computed samples"}
        atomic_json(model_dir / "metrics.json", metrics)
        print(f"[{model_id}] COMPLETE", flush=True)


def fmt(x, percent=False):
    if x is None:
        return "N/A"
    return f"{x * 100:.2f}" if percent else f"{x:.3f}"


def publish_summary(out, models):
    lines = ["=== E1 PILOT BEHAVIOR SUMMARY ===",
             "D/B: diagnostic log-probability margins; other rates below are percentages.",
             "Diag4: all 4 diagnostic judgments correct; StrictEM: native complete-schema exact match.",
             "SemV/SemR/SemJ: predeclared compatibility validity/records/joint; not strict schema."]
    all_metrics = {}
    for model_id in models:
        p = out / model_id / "metrics.json"
        if not p.is_file():
            lines.append(model_id + ": NOT_COMPLETED"); continue
        m = read_json(p); all_metrics[model_id] = m
        d, native, semantic = m["diagnostic"], m["strict_native"], m["semantic_native"]
        c = semantic["counts"]
        lines.append(f"{model_id}: D={fmt(d['D_mean'])} B={fmt(d['B_mean'])} "
                     f"Diag4={fmt(d['four_cell_accuracy'], True)} StrictEM={fmt(native['complete_output_accuracy_all'], True)} "
                     f"SemV={fmt(semantic['validity_accuracy_all'], True)} SemR={fmt(semantic['state_record_accuracy_all'], True)} "
                     f"SemJ={fmt(semantic['joint_accuracy_all'], True)}")
        lines.append(f"  semFR={c['false_rejection']}/{native['gold_valid_count']} semFA={c['false_acceptance']}/{native['gold_invalid_count']} "
                     f"unscoredV={c['validity_unscored']} unusableR={c['records_unusable']} limitHits={m['generation_limit_hits']} "
                     f"mean_seconds={fmt(m['timing']['sample_seconds_mean'])}")
    lines.extend([f"Completed models: {len(all_metrics)}/{len(models)}", "Pilot only: no head intervention, no confirmatory statistical claim.",
                  "Saved: " + str(out / "summary.json")])
    atomic_json(out / "summary.json", {"completed_models": list(all_metrics), "planned_models": models,
                                      "models": all_metrics})
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def self_test():
    scorer = load_helper("a5_test_scorer", SCORER_FILE)
    passed = []
    def check(name, predicate):
        if not predicate:
            raise AssertionError(name)
        passed.append(name)
    valid = {"is_valid": True, "state_changes": [{"step": 1, "from": "S0", "to": "S1"}], "first_invalid_step": None}
    invalid = {"is_valid": False, "state_changes": [], "first_invalid_step": 1}
    row = {"protocol": {"initial_state": "S0"}, "label": valid}
    check("alias_and_trajectory_mapping", semantic_fields(row, '{"valid":true,"trajectory":["S0","S1"]}', scorer)["joint_correct"])
    check("current_state_cannot_reconstruct_records", semantic_fields(row, '{"valid":true,"current_state":"S1"}', scorer)["records_unusable"])
    check("conflicting_aliases_unscorable", semantic_fields(row, '{"is_valid":false,"valid":true}', scorer)["validity_unscored"])
    check("wrong_initial_state_rejected", semantic_fields(row, '{"valid":true,"trajectory":["OTHER","S1"]}', scorer)["records_unusable"])
    empty = {"protocol": {"initial_state": "S0"}, "label": invalid}
    check("initial_state_only_encodes_empty_prefix", semantic_fields(empty, '{"valid":false,"trajectory":["S0"]}', scorer)["joint_correct"])
    rows, results = [], {}
    for rule in ("A", "B"):
        for history in ("h0", "h1"):
            ok = (rule == "A") == (history == "h0")
            tid = rule + history
            label = valid if ok else invalid
            rows.append({"trace_id": tid, "quartet_id": "q", "canonical_family_id": "q", "pair_id": rule,
                         "rule_condition": rule, "history_condition": history, "critical_step": 2,
                         "label": label, "protocol": {"initial_state": "S0"}})
            results[tid] = {"raw_prediction": json.dumps(label), "logp_true": -1. if ok else -3.,
                            "logp_false": -3. if ok else -1., "margin": 2. if ok else -2.,
                            "seconds": 1., "hit_max_new_tokens": False}
    m = aggregate_results(rows, results, scorer)
    check("four_cell_D_formula", m["diagnostic"]["D_mean"] == 4)
    check("balanced_acceptance_B", m["diagnostic"]["B_mean"] == 0)
    check("complete_quartet_scoring", m["diagnostic"]["four_cell_accuracy"] == 1 and m["strict_native"]["complete_output_accuracy_all"] == 1)
    shifted = {k: {**v, "logp_true": v["logp_true"] - 1, "logp_false": v["logp_false"] - 2, "margin": v["margin"] + 1} for k, v in results.items()}
    m2 = aggregate_results(rows, shifted, scorer)
    check("uniform_bias_changes_B_not_D", m2["diagnostic"]["D_mean"] == 4 and m2["diagnostic"]["B_mean"] == 1)
    bad = {k: {**v, "raw_prediction": "not JSON"} for k, v in results.items()}
    m3 = aggregate_results(rows, bad, scorer)
    check("parse_failures_keep_denominator", m3["strict_native"]["count"] == 4 and m3["semantic_native"]["validity_accuracy_all"] == 0)
    try:
        aggregate_results(rows, {k: v for k, v in results.items() if k != "Ah0"}, scorer)
    except ValueError:
        check("incomplete_coverage_blocks_final_metrics", True)
    else:
        raise AssertionError("Missing result did not block metrics")
    print(f"Pilot runner CPU self-tests: {len(passed)}/{len(passed)} PASS. GPU execution still requires server validation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=list(MODEL_IDS))
    parser.add_argument("--worker", choices=MODEL_IDS, help=argparse.SUPPRESS)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cuda-check-only", action="store_true", help="Tiny device initialization test, without model loading")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.cuda_check_only:
        try:
            import torch
            check = initialize_cuda(torch)
            print("=== CUDA INITIALIZATION CHECK ===", flush=True)
            print(json.dumps(check, ensure_ascii=False, indent=2), flush=True)
            return 0
        except Exception as exc:
            print(f"CUDA CHECK ERROR: {type(exc).__name__}: {exc}", flush=True)
            print(traceback.format_exc(), flush=True)
            return 1
    if args.pilot_dir is None or args.output_dir is None:
        parser.error("--pilot-dir and --output-dir are required")
    args.pilot_dir = args.pilot_dir.resolve(); args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        try:
            worker(args)
        except Exception as exc:
            atomic_json(args.output_dir / args.worker / "error.json", {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            print(f"[{args.worker}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            print(traceback.format_exc(), flush=True)
            return 1
        return 0
    try:
        with process_lock(args.output_dir / "controller.lock"):
            scorer = load_helper("a5_controller_scorer", SCORER_FILE)
            scorer.self_test()
            manifest, rows = load_pilot(args.pilot_dir, scorer)
            config = build_identity(args, manifest, rows)
            config_hash = object_hash(config)
            config_file = args.output_dir / "run_config.json"
            if config_file.is_file():
                old = read_json(config_file)
                if old.get("config_hash") != config_hash or stable(old.get("configuration")) != stable(config):
                    raise ValueError("Output directory belongs to a different configuration. Use a new directory; existing samples preserved.")
            else:
                other = [p for p in args.output_dir.iterdir() if p.name not in ("controller.lock", "controller_error.json")]
                if other:
                    raise ValueError("Refusing to initialize in a nonempty output directory without its run configuration")
                atomic_json(config_file, {"config_hash": config_hash, "configuration": config})
            print("Output directory:", args.output_dir, flush=True)
            for index, model_id in enumerate(args.models, 1):
                print(f"=== Model {index}/{len(args.models)}: {model_id} ===", flush=True)
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", model_id,
                           "--pilot-dir", str(args.pilot_dir), "--output-dir", str(args.output_dir), "--root", str(args.root)]
                code = subprocess.run(command, check=False).returncode
                if code:
                    publish_summary(args.output_dir, args.models)
                    raise RuntimeError(f"Worker {model_id} stopped; inspect {args.output_dir / model_id / 'error.json'}. Completed samples preserved.")
            publish_summary(args.output_dir, args.models)
    except Exception as exc:
        atomic_json(args.output_dir / "controller_error.json", {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        print("ERROR:", str(exc), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

