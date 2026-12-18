"""Bound R0.11 three-seed Gemma 31B trainer.

CPU-only by default. --bind-training validates frozen provenance and writes a
training-side binding only. GPU training is blocked until a separate final
formal_run_binding.json binds both trainer AND analyzer and explicitly grants
the training gate. No evaluator, scoring, or paper output is implemented here.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(os.environ.get("EXPERIMENT_ROOT", "./experiment_workspace"))
ENV = ROOT / "revision_env_v1"
PLAN_DIR = ROOT / "r0_11_primary_plan_tnsu_9ap"
F_RUN = ROOT / "r0_12f_training_9dmnpvsm"
PLAN_HASH = "8684b91c4a5c2f354e8d3eae7c2d2905911858334dedc65362023f694fc98664"
F_STATUS = "R0_12F_REAL_DATA_PREFLIGHT_PASS_FORMAL_RUNNER_PENDING"
F_POLICY_AMENDMENT = "numerical_policy_amendment.json"
FILES = (
    "A5_R1_formal_trainer.py",
    "A5_R0_12F_runtime.py",
    "A5_R0_12F_training_preflight.py",
    "A5_R0_12_evidence.py",
    "A5_R0_12E_math_replay.py",
    "A5_R0_12E_worker.py",
)
E_HASHES = {
    "A5_R0_12E_math_replay.py": "e219fe5939885feb66f4c19073ac4988e98856063f45bde61300ebe33cd6b0ca",
    "A5_R0_12E_worker.py": "602ab5743931af17a6a5704882e1981b6ba03400fbe09c05566d112d7a1de34a",
}
PLAN_FILE_HASHES = {
    "A5_R0_11_freeze_primary_plan.py": "abee68d2ff8810b175dd6892306e7b1458a4ef698e1ba050d6d16f3572391b92",
    "A5_R0_12_evidence.py": "434f4c3041130d1fd9a24a27c8682d271626cba39b775649906f4685161ac9e0",
}
EXPECTED_POLICY = {
    "logical_update_sizes": [8, 8, 2],
    "checkpoint_after_update": 2,
    "state_after_restore": "Exact adapter/optimizer/scheduler/RNG/cursor equality before next update",
    "next_update_float_tensor_tolerance": {"atol": 1e-7, "rtol": 1e-5},
    "probe_logits_tolerance": {"atol": 1e-4, "rtol": 1e-5},
    "probe_generated_tokens": "EXACT",
    "formal_training_ready": False,
    "formal_evaluation_ready": False,
}
FORMAL_POLICY = {
    "scope": "FROZEN_R011_FORMAL_SFT_TRAINING",
    "numerical_execution": "FULL_WORKER_STRICT_DETERMINISTIC_MATH_SDPA",
    "deterministic_algorithms": True,
    "deterministic_warn_only": False,
    "sdpa_backend": "MATH_ONLY",
    "automatic_fallback": False,
    "automatic_tolerance_relaxation": False,
    "adapter_initialization": "Fresh seeded adapter for each formal seed; never reuse engineering adapters",
    "checkpoint_policy": "Every 100 global updates and each epoch end; retain all checkpoints",
    "selection": "Final epoch 3/update 612 for every fixed seed; no dev/test/model-seed selection",
    "plan_scientific_recipe_unchanged": True,
}
GPU_LOCK = ROOT / ".r0_05_gpu.lock"
CHECKPOINT_COUNT = 27
# Conservative capacity estimate for 45,015,040 trainable parameters, their
# AdamW moments, and adapter weights. The additional 12 GiB reserve is retained
# from the validated R0.12F engineering policy; this is an admission check, not
# a claim that every checkpoint has this exact size.
CHECKPOINT_ESTIMATE_BYTES = int(0.6 * 1024**3)
DISK_RESERVE_BYTES = 12 * 1024**3


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result
    def reject(value):
        raise RuntimeError("Nonfinite JSON constant: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique, parse_constant=reject)


def save_new(path, value):
    path = Path(path)
    need(not path.is_symlink(), "Symlink output rejected: " + str(path))
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def implementation_hashes():
    result = {}
    for name in FILES:
        path = (Path(__file__).resolve(strict=True) if name == "A5_R1_formal_trainer.py"
                else ROOT / name)
        need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
             "Missing/unsafe bound implementation source: " + str(path))
        result[name] = sha(path)
    return result


def import_file(name, path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "Missing pinned helper: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    need(spec is not None and spec.loader is not None, "Could not import " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_tree_manifest(folder, manifest):
    folder = Path(folder).resolve(strict=True)
    expected = manifest.get("files_sha256")
    need(isinstance(expected, dict) and expected, "Missing artifact hash manifest")
    actual = set()
    for relative, wanted in expected.items():
        rel = PurePosixPath(relative)
        need(not rel.is_absolute() and ".." not in rel.parts and "\\" not in relative,
             "Unsafe manifest path: " + relative)
        path = folder.joinpath(*rel.parts)
        need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
             "Missing/unsafe artifact: " + relative)
        need(sha(path) == wanted, "Artifact hash mismatch: " + relative)
        actual.add(path.relative_to(folder).as_posix())
    entries = list(folder.rglob("*"))
    need(not any(p.is_symlink() for p in entries), "Linked entry found in bound artifact tree")
    present = {p.relative_to(folder).as_posix() for p in entries
               if p.is_file()
               and p.relative_to(folder).as_posix() not in {"freeze_complete.json", "preflight_complete.json"}}
    need(actual == present, "Artifact file set differs from its completion manifest")
    return expected


def verify_f_workers(folder, binding_sha):
    reports = {}
    for worker in ("continuous", "resume"):
        subdir = Path(folder) / worker
        done = read(subdir / "worker_complete.json")
        need(done.get("status") == "R0_12F_WORKER_PASS"
             and done.get("runtime_binding_sha256") == binding_sha,
             "R0.12F worker is incomplete or bound differently: " + worker)
        need(type(done.get("pid")) is int, "R0.12F worker PID missing: " + worker)
        for name, expected in done.get("files_sha256", {}).items():
            rel = PurePosixPath(name)
            need(len(rel.parts) == 1 and rel.name == name, "Unsafe R0.12F worker payload name")
            file = subdir / name
            need(file.is_file() and not file.is_symlink() and sha(file) == expected,
                 "R0.12F worker artifact hash differs: " + worker + "/" + name)
        report = read(subdir / "report.json")
        need(report.get("status") == "R0_12F_WORKER_PASS"
             and report.get("execution_policy_scope", "").startswith("Strict/math"),
             "R0.12F worker report status/policy scope differs: " + worker)
        expected_generated = 4 if worker == "continuous" else 14
        need(report.get("engineering_generated_sequences") == expected_generated,
             "R0.12F worker generation count differs: " + worker)
        flags = report.get("execution_policy_active_before_tail")
        need(flags == {"deterministic_algorithms": True, "deterministic_warn_only": False,
                       "math_sdp": True, "flash_sdp": False,
                       "efficient_sdp": False, "cudnn_sdp": False},
             "R0.12F worker did not record strict/math flags: " + worker)
        need(report.get("execution_policy_active_after_tail") == flags,
             "R0.12F worker policy changed during execution: " + worker)
        reports[worker] = (done, report)
    need(reports["continuous"][0]["pid"] != reports["resume"][0]["pid"],
         "R0.12F continuous and resume were not distinct processes")
    resume_checks = reports["resume"][1].get("checks", {})
    need(resume_checks.get("fresh_process_restored_state_exact", {}).get("all_tensors_exact") is True,
         "R0.12F checkpoint restore was not exact")
    need(resume_checks.get("next_update_adapter", {}).get("within_original_tolerance") is True
         and resume_checks.get("next_update_optimizer", {}).get("within_original_tolerance") is True,
         "R0.12F next-update comparison failed fixed tolerance")
    probe = resume_checks.get("fresh_process_next_update_logits_and_tokens", {})
    need(probe.get("within_original_tolerance") is True and probe.get("generated_tokens_exact") is True,
         "R0.12F resumed probe comparison failed")
    need(resume_checks.get("forced_1024_total_token_capacity", {}).get("status") == "PASS",
         "R0.12F capacity probe is missing")
    return {"continuous_pid": reports["continuous"][0]["pid"],
            "resume_pid": reports["resume"][0]["pid"],
            "fresh_restore_exact": True, "fixed_tolerance_replay": True,
            "resume_probe_tokens_exact": True, "worker_outputs_verified": True}


def verify_f_report(receipt, report):
    need(receipt.get("status") == F_STATUS and report.get("status") == F_STATUS,
         "R0.12F full strict/math preflight has not passed")
    need(receipt.get("plan_hash") == PLAN_HASH and report.get("plan_hash") == PLAN_HASH,
         "R0.12F plan hash differs")
    for key in ("formal_training_ready", "formal_evaluation_ready", "formal_runner_analyzer_bound"):
        need(receipt.get(key) is False and report.get(key) is False,
             "R0.12F must remain engineering-only at this stage: " + key)
    need(receipt.get("formal_outputs_generated") == 0 and report.get("formal_outputs_generated") == 0
         and report.get("formal_training_started") is False,
         "R0.12F unexpectedly contains formal work")
    checks = {
        "engineering_unique_train_rows": 18,
        "engineering_actual_train_microbatches": 20,
        "engineering_logical_updates": 3,
        "engineering_executed_updates_including_resume": 4,
        "engineering_unique_dev_rows": 12,
        "engineering_generated_sequences": 18,
        "fresh_token_mask_rows": 1986,
    }
    for key, expected in checks.items():
        need(report.get(key) == expected, "R0.12F report count mismatch: " + key)
    need(report.get("forced_capacity_prompt_and_new_tokens") == [512, 512]
         and report.get("full_weights_rehashed_before_and_after") is True,
         "R0.12F capacity or base-weight check missing")
    need(receipt.get("engineering_generated_sequences") == 18
         and receipt.get("new_engineering_adapter") is True
         and receipt.get("old_scientific_plan_modified") is False,
         "R0.12F completion scope differs")
    before = report.get("weight_hashes_before")
    after = report.get("weight_hashes_after")
    need(isinstance(before, dict) and isinstance(after, dict)
         and len(before) == 2 and set(before) == set(after) and before == after,
         "R0.12F did not record matching complete hashes for both base weight shards")


def validate_epoch_orders(orders, train_map, seeds=(101, 102, 103)):
    """Validate exact frozen window counts, complete-pair windows and row coverage."""
    need(isinstance(orders, list), "training_order.json must be a list")
    need(len(train_map) == 1626, "Expected exact R0.11 1,626-row training cache")
    need(len(orders) == 3 * 612, "Expected 1,836 frozen optimizer windows")
    by_seed = {seed: [] for seed in seeds}
    for item in orders:
        need(type(item.get("seed")) is int and item["seed"] in by_seed, "Unexpected seed in order")
        by_seed[item["seed"]].append(item)
    for seed in seeds:
        items = by_seed[seed]
        need(len(items) == 612, f"Seed {seed}: expected 612 windows")
        need([x["optimizer_update"] for x in items] == list(range(1, 613)),
             f"Seed {seed}: optimizer updates are not contiguous")
        for epoch in (1, 2, 3):
            current = [x for x in items if x.get("epoch") == epoch]
            need(len(current) == 204, f"Seed {seed} epoch {epoch}: expected 204 windows")
            need([x["microbatch_count"] for x in current] == [8] * 203 + [2],
                 f"Seed {seed} epoch {epoch}: wrong 8+2 tail schedule")
            need([x["per_example_loss_divisor"] for x in current] == [8] * 203 + [2],
                 f"Seed {seed} epoch {epoch}: wrong per-example loss divisor")
            need(current[-1].get("epoch_end") is True and all(not x.get("epoch_end") for x in current[:-1]),
                 f"Seed {seed} epoch {epoch}: epoch-end flag differs")
            ids = []
            for item in current:
                trace_ids = item.get("trace_ids")
                need(isinstance(trace_ids, list) and len(trace_ids) == item["microbatch_count"],
                     "Order window/trace count mismatch")
                need(len(trace_ids) == len(set(trace_ids)), "Duplicate trace in a training window")
                pairs = {}
                for trace_id in trace_ids:
                    need(trace_id in train_map, "Training order references unknown trace: " + str(trace_id))
                    row = train_map[trace_id]
                    pair_id = row.get("pair_id")
                    need(isinstance(pair_id, str), "Missing pair_id in token cache")
                    pairs[pair_id] = pairs.get(pair_id, 0) + 1
                need(all(count == 2 for count in pairs.values()), "Training window splits a valid/invalid pair")
                ids.extend(trace_ids)
            need(len(ids) == 1626 and len(set(ids)) == 1626 and set(ids) == set(train_map),
                 f"Seed {seed} epoch {epoch}: rows do not cover the training set exactly")
            need(current[-1]["optimizer_update"] == 204 * epoch,
                 f"Seed {seed} epoch {epoch}: endpoint update differs")
    return {"seeds": list(seeds), "epochs_per_seed": 3, "updates_per_epoch": 204,
            "updates_per_seed": 612, "total_updates": 1836, "rows_per_epoch": 1626,
            "windows_per_epoch": [8] * 203 + [2], "pair_complete_windows": True}


def checkpoints_after_update(step):
    need(type(step) is int and 1 <= step <= 612, "Invalid formal update")
    return step % 100 == 0 or step in (204, 408, 612)


def next_cursor(seed, item, order_hash, rows):
    update = item["optimizer_update"]
    next_item = rows[update] if update < len(rows) else None
    return {
        "scope": "FORMAL_TRAINING",
        "seed": seed,
        "completed_updates": update,
        "next_window_index": update,
        "next_update": update + 1,
        "next_epoch": None if next_item is None else next_item["epoch"],
        "next_epoch_update_index": None if next_item is None else
            next_item["optimizer_update"] - (next_item["epoch"] - 1) * 204,
        "next_trace_ids": [] if next_item is None else list(next_item["trace_ids"]),
        "training_order_sha256": order_hash,
        "selection": "All frozen rows and frozen order; no test-based selection",
    }


def verify_release_binding(release, trainer_binding, trainer_sha):
    need(release.get("format") == "R1_FORMAL_RUN_BINDING_V1",
         "Combined binding format differs")
    need(release.get("status") == "R1_FORMAL_IMPLEMENTATION_BOUND_RUN_PENDING",
         "Final combined runner/analyzer binding is missing or incomplete")
    need(release.get("formal_training_authorized") is True
         and release.get("formal_outputs_authorized") is True,
         "Combined binding has not explicitly authorized formal training")
    need(release.get("plan_hash") == PLAN_HASH, "Formal release plan hash differs")
    need(Path(release.get("training_binding_path", "")).resolve(strict=True)
         == Path(trainer_binding).resolve(strict=True),
         "Combined binding names a different training-side binding path")
    need(release.get("training_binding_sha256") == sha(trainer_binding),
         "Training-side binding bytes differ")
    need(release.get("trainer_sha256") == trainer_sha, "Formal trainer code changed after binding")

    # The final authorization must bind the actual frozen data/statistics contract,
    # not only executable source files. Otherwise a hand-written release JSON could
    # authorize training before either analysis or evaluation inputs were frozen.
    for role in ("analysis_binding", "evaluation_binding"):
        path_key = role + "_path"
        file_hash_key = role + "_file_sha256"
        value_hash_key = role + "_sha256"
        path_value = release.get(path_key)
        file_hash = release.get(file_hash_key)
        value_hash = release.get(value_hash_key)
        need(isinstance(path_value, str) and Path(path_value).is_absolute(),
             "Combined binding lacks an absolute " + role + " path")
        bound_path = Path(path_value)
        need(bound_path.is_file() and not any(p.is_symlink() for p in (bound_path, *bound_path.parents)),
             "Missing/unsafe combined " + role + " file")
        need(isinstance(file_hash, str) and sha(bound_path) == file_hash,
             "Combined " + role + " file bytes differ")
        bound_value = read(bound_path)
        need(bound_value.get("plan_hash") == PLAN_HASH,
             "Combined " + role + " plan hash differs")
        need(bound_value.get(value_hash_key) == value_hash,
             "Combined " + role + " internal hash differs")

        receipt_path_value = release.get(role + "_receipt_path")
        receipt_hash = release.get(role + "_receipt_sha256")
        need(isinstance(receipt_path_value, str) and Path(receipt_path_value).is_absolute(),
             "Combined binding lacks an absolute " + role + " receipt path")
        receipt_path = Path(receipt_path_value)
        need(receipt_path.is_file() and not any(p.is_symlink() for p in (receipt_path, *receipt_path.parents))
             and isinstance(receipt_hash, str) and sha(receipt_path) == receipt_hash,
             "Combined " + role + " completion receipt bytes differ")
        receipt = read(receipt_path)
        expected_receipt_status = ("R1_ANALYSIS_BINDING_FROZEN_NO_INFERENCE"
                                   if role == "analysis_binding"
                                   else "R1_EVALUATION_BINDING_FROZEN_NO_INFERENCE")
        need(receipt.get("status") == expected_receipt_status
             and receipt.get("plan_hash") == PLAN_HASH
             and receipt.get(value_hash_key) == value_hash,
             "Combined " + role + " completion receipt/status differs")
        need(receipt.get("formal_outputs", 0) == 0,
             "A formal output was already generated before final release binding")

        if role == "analysis_binding":
            analysis_payload = dict(bound_value)
            embedded_hash = analysis_payload.pop("analysis_binding_sha256", None)
            need(embedded_hash == digest(analysis_payload)
                 and bound_value.get("format") == "R1_FORMAL_ANALYSIS_BINDING_V1",
                 "Analysis binding internal digest/format is invalid")
            need(bound_value.get("evaluation_binding_sha256")
                 == release.get("evaluation_binding_sha256"),
                 "Analysis and evaluation binding hashes do not agree")
            need(bound_value.get("analysis_source_sha256") == release.get("analyzer_sha256"),
                 "Analysis binding does not name the bound analyzer bytes")
        else:
            need(bound_value.get("format") == "R1_EVALUATION_BINDING_V1"
                 and bound_value.get("status") == "R1_EVALUATION_BINDING_FROZEN_NO_INFERENCE"
                 and bound_value.get("evaluation_script_sha256") == release.get("evaluator_sha256")
                 and bound_value.get("analysis_binding_sha256") == release.get("analysis_binding_sha256"),
                 "Evaluation binding format/source/analysis identity differs")
            payload = {
                "evaluation_script_sha256": bound_value.get("evaluation_script_sha256"),
                "raw_schema_sha256": bound_value.get("raw_schema_sha256"),
                "plan_hash": bound_value.get("plan_hash"),
                "conditions": bound_value.get("conditions"),
                "splits": bound_value.get("splits"),
            }
            need(bound_value.get("evaluation_binding_sha256") == digest(payload),
                 "Evaluation binding digest is invalid")
            need(bound_value.get("evaluation_binding_sha256")
                 == release.get("evaluation_binding_sha256"),
                 "Combined evaluation binding digest differs")

    implementation = release.get("implementation_sha256")
    need(isinstance(implementation, dict) and implementation,
         "Combined binding lacks the frozen implementation hash set")
    trainer_path = Path(__file__).resolve(strict=True)
    need(implementation.get(str(trainer_path)) == trainer_sha,
         "Combined implementation set does not bind this trainer")
    for role in ("analyzer", "evaluator"):
        path_field, hash_field = role + "_path", role + "_sha256"
        path_value, hash_value = release.get(path_field), release.get(hash_field)
        need(isinstance(path_value, str) and Path(path_value).is_absolute(),
             "Combined binding lacks an absolute " + role + " path")
        path = Path(path_value)
        need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
             "Missing/unsafe combined " + role + " source")
        need(isinstance(hash_value, str) and len(hash_value) == 64
             and all(c in "0123456789abcdef" for c in hash_value)
             and sha(path) == hash_value,
             "Combined " + role + " source hash differs")
        need(implementation.get(str(path.resolve(strict=True))) == hash_value,
             "Combined implementation set omits the bound " + role)
    for source_path, expected_hash in implementation.items():
        path = Path(source_path)
        need(path.is_absolute() and path.is_file()
             and not any(p.is_symlink() for p in (path, *path.parents))
             and isinstance(expected_hash, str) and len(expected_hash) == 64
             and all(c in "0123456789abcdef" for c in expected_hash)
             and sha(path) == expected_hash,
             "A source in the combined implementation set changed: " + str(path))
    return True


def verify_sources_and_bind(output_dir):
    """CPU-only source, F receipt, R0.11 plan and training-token-cache binding."""
    requested_output = Path(output_dir)
    need(not any(p.is_symlink() for p in (requested_output, *requested_output.parents)),
         "Symlink output path rejected")
    output_dir = requested_output.resolve()
    need(output_dir.parent == ROOT and output_dir.name.startswith("r1_formal_trainer_bind_"),
         "Binding output must be a new ./experiment_workspace/r1_formal_trainer_bind_* directory")
    need(not output_dir.exists(), "Binding output already exists; preserve it and choose a new directory")
    need(sys.platform == "linux" and Path(sys.prefix).resolve() == ENV.resolve(strict=True),
         "Run the bound freeze command in the pinned revision environment")
    need(PLAN_DIR.is_dir() and not PLAN_DIR.is_symlink(), "Frozen R0.11 plan is missing")
    need(F_RUN.is_dir() and not F_RUN.is_symlink(), "R0.12F preflight directory is missing")

    for name, expected in PLAN_FILE_HASHES.items():
        path = ROOT / name
        need(path.is_file() and sha(path) == expected, "R0.11 bound source changed: " + name)
    for name, expected in E_HASHES.items():
        path = ROOT / name
        need(path.is_file() and sha(path) == expected, "R0.12E strict/math helper changed: " + name)

    freeze_receipt = read(PLAN_DIR / "freeze_complete.json")
    need(freeze_receipt.get("status") == "R0_11_PLAN_FROZEN_RUNNER_PENDING"
         and freeze_receipt.get("plan_hash") == PLAN_HASH
         and freeze_receipt.get("formal_training_started") is False
         and freeze_receipt.get("formal_outputs_generated") == 0,
         "R0.11 freeze receipt scope/hash differs")
    plan_manifest = verify_tree_manifest(PLAN_DIR, freeze_receipt)
    plan_record = read(PLAN_DIR / "plan.json")
    need(plan_record.get("plan_hash") == PLAN_HASH and digest(plan_record["plan"]) == PLAN_HASH,
         "Frozen R0.11 plan content/hash differs")
    plan = plan_record["plan"]
    need(plan["training"]["seeds"] == [101, 102, 103]
         and plan["training"]["epochs"] == 3
         and plan["training"]["optimizer_updates_per_seed"] == 612
         and plan["training"]["total_optimizer_updates"] == 1836
         and plan["training"]["total_microbatches"] == 14634,
         "Frozen training schedule/seed count differs")
    need(plan["training"]["checkpoint_saves"] == "Every 100 updates and each epoch end; preserve run-owned artifacts, no automatic historical deletion.",
         "Frozen checkpoint policy differs")
    orders = read(PLAN_DIR / "training_order.json")

    f_receipt = read(F_RUN / "preflight_complete.json")
    f_manifest = verify_tree_manifest(F_RUN, f_receipt)
    f_report = read(F_RUN / "report.json")
    verify_f_report(f_receipt, f_report)
    binding_path = F_RUN / "runtime_binding.json"
    need(binding_path.is_file() and not binding_path.is_symlink(), "R0.12F runtime binding missing")
    f_binding = read(binding_path)
    f_binding_sha = sha(binding_path)
    need(f_binding_sha == f_receipt["runtime_binding_sha256"]
         and f_binding.get("format") == "R0_12F_ENGINEERING_BINDING_V1"
         and f_binding.get("plan_hash") == PLAN_HASH
         and f_binding.get("formal_outputs_permitted") is False,
         "R0.12F runtime binding differs or permits formal output")
    need(sha(F_RUN / F_POLICY_AMENDMENT) == f_binding["numerical_policy_amendment_sha256"],
         "R0.12F numerical policy amendment changed")
    need(f_binding["policy"]["deterministic_algorithms"] is True
         and f_binding["policy"]["deterministic_warn_only"] is False
         and f_binding["policy"]["sdpa_backend"] == "MATH_ONLY"
         and f_binding["policy"]["automatic_backend_fallback"] is False,
         "F strict/math numerical execution policy differs")
    amendment = read(F_RUN / F_POLICY_AMENDMENT)
    need(amendment.get("format") == "R0_12F_ENGINEERING_NUMERICAL_POLICY_AMENDMENT_V1"
         and amendment.get("scientific_plan_hash") == PLAN_HASH
         and amendment.get("scientific_plan_modified") is False
         and amendment.get("scientific_recipe_changes") is False
         and amendment.get("formal_outputs_permitted") is False
         and amendment.get("old_engineering_adapter_reuse") is False
         and amendment.get("new_policy") == f_binding["policy"]
         and amendment.get("implementation_sha256") == f_binding["implementation_sha256"],
         "R0.12F amendment does not exactly bind its no-science-change strict/math policy")
    runtime_binding_impl = f_binding["implementation_sha256"]
    for name in ("A5_R0_12F_training_preflight.py", "A5_R0_12F_runtime.py", "A5_R0_12_evidence.py"):
        need(runtime_binding_impl.get(name) == sha(ROOT / name),
             "F implementation source hash differs: " + name)

    f_controller = import_file("_r1_f_controller", ROOT / "A5_R0_12F_training_preflight.py")
    need(f_binding["policy"] == f_controller.POLICY,
         "R0.12F policy differs from the hash-bound controller policy")
    f_worker_summary = verify_f_workers(F_RUN, f_binding_sha)
    f_candidate = f_controller.verify_candidate_evidence(deep=True)
    evidence = import_file("_r1_evidence", ROOT / "A5_R0_12_evidence.py")
    ctx = evidence.load_bound_plan(PLAN_DIR)
    need(ctx["plan_hash"] == PLAN_HASH, "Evidence helper loaded another plan")
    train_map, dev_map = f_controller.load_caches(F_RUN, f_binding, evidence)
    order_check = validate_epoch_orders(orders, train_map)
    need(len(dev_map) == 360, "Expected 360 train-independent dev cache rows")
    evidence.recheck_guard(ctx["guard"])

    impl_hashes = implementation_hashes()
    need(impl_hashes["A5_R1_formal_trainer.py"] == sha(__file__),
         "Current trainer hash could not be self-bound")
    disk_capacity_preflight = check_disk_capacity()
    bound = {
        "format": "R1_FORMAL_TRAINER_BINDING_V1",
        "status": "R1_TRAINER_BOUND_ANALYZER_PENDING",
        "scope": "Training implementation and provenance binding only; not joint release authorization",
        "plan_hash": PLAN_HASH,
        "plan_directory": str(PLAN_DIR),
        "plan_files_sha256": plan_manifest,
        "plan_freeze_receipt_sha256": sha(PLAN_DIR / "freeze_complete.json"),
        "training_order_sha256": sha(PLAN_DIR / "training_order.json"),
        "training_order_object_sha256": digest(orders),
        "source_guard_sha256": sha(PLAN_DIR / "source_guard.json"),
        "f_preflight_directory": str(F_RUN),
        "f_preflight_receipt_sha256": sha(F_RUN / "preflight_complete.json"),
        "f_preflight_files_sha256": f_manifest,
        "f_report_sha256": sha(F_RUN / "report.json"),
        "f_runtime_binding_sha256": f_binding_sha,
        "f_numerical_policy_amendment_sha256": f_binding["numerical_policy_amendment_sha256"],
        "f_candidate_evidence": f_candidate,
        "f_worker_verification": f_worker_summary,
        "fresh_train_token_cache_sha256": f_binding["token_cache_sha256"]["train_token_cache.jsonl"],
        "fresh_dev_token_cache_sha256": f_binding["token_cache_sha256"]["dev_token_cache.jsonl"],
        "runner_source_sha256": impl_hashes,
        "evidence_source_guard_sha256": digest(ctx["guard"]),
        "training_schedule_validation": order_check,
        "training_configuration": plan["training"],
        "formal_execution_policy": FORMAL_POLICY,
        "disk_capacity_policy": {
            "checkpoint_count_all_seeds": CHECKPOINT_COUNT,
            "conservative_bytes_per_checkpoint": CHECKPOINT_ESTIMATE_BYTES,
            "additional_reserve_bytes": DISK_RESERVE_BYTES,
            "minimum_free_bytes": CHECKPOINT_COUNT * CHECKPOINT_ESTIMATE_BYTES + DISK_RESERVE_BYTES,
            "estimate_is_not_exact_checkpoint_size": True,
        },
        "disk_capacity_preflight": disk_capacity_preflight,
        "formal_training_started": False,
        "formal_outputs_generated": 0,
        "formal_training_authorized": False,
        "analyzer_bound": False,
        "required_final_authorization": "A separate combined formal_run_binding.json must bind this exact training binding and analyzer before --train-seed is accepted.",
    }
    output_dir.mkdir(parents=True)
    save_new(output_dir / "training_binding.json", bound)
    bound_sha = sha(output_dir / "training_binding.json")
    save_new(output_dir / "bind_complete.json", {
        "status": bound["status"], "plan_hash": PLAN_HASH,
        "training_binding_sha256": bound_sha, "implementation_sha256": impl_hashes,
        "formal_training_started": False, "formal_outputs_generated": 0,
        "formal_training_authorized": False, "analyzer_bound": False,
    })
    return output_dir, bound, bound_sha


def load_runtime_modules():
    engine = import_file("_r1_runtime", ROOT / "A5_R0_12F_runtime.py")
    policy_worker = import_file("_r1_policy_worker", ROOT / "A5_R0_12E_worker.py")
    evidence = import_file("_r1_evidence", ROOT / "A5_R0_12_evidence.py")
    return engine, policy_worker, evidence


def _train_seed_locked(seed, output, *, resume_from=None, release_binding_path=None,
                       disk_capacity=None):
    """One predeclared seed per process; only callable with final combined release authorization."""
    need(seed in (101, 102, 103), "Seed is outside the frozen R0.11 set")
    requested_output = Path(output)
    need(not any(p.is_symlink() for p in (requested_output, *requested_output.parents)),
         "Symlink seed output path rejected")
    output = requested_output.resolve()
    need(output.parent == ROOT and output.name.startswith(f"r1_formal_seed{seed}_"),
         "Formal seed output must be a new ./experiment_workspace/r1_formal_seed{seed}_* directory")
    need(not output.exists(), "Seed attempt directory already exists; preserve it and choose a fresh attempt directory")
    binding_path = ROOT / "r1_formal_trainer_binding" / "training_binding.json"
    # The combined binder will provide this server path when integrating the evaluator.
    if not binding_path.exists():
        candidates = sorted(ROOT.glob("r1_formal_trainer_bind_*/training_binding.json"))
        need(len(candidates) == 1, "Expected exactly one CPU-verified trainer binding")
        binding_path = candidates[0]
    need(binding_path.resolve(strict=True) == binding_path
         and binding_path.is_relative_to(ROOT.resolve(strict=True))
         and not any(p.is_symlink() for p in (binding_path, *binding_path.parents)),
         "Unsafe training-side binding path")
    trainer_binding = read(binding_path)
    binding_done_path = binding_path.parent / "bind_complete.json"
    need(binding_done_path.is_file()
         and not any(p.is_symlink() for p in (binding_done_path, *binding_done_path.parents)),
         "Training binding receipt missing/unsafe")
    binding_done = read(binding_done_path)
    need(binding_done["training_binding_sha256"] == sha(binding_path)
         and binding_done["status"] == "R1_TRAINER_BOUND_ANALYZER_PENDING",
         "Training binding completion receipt differs")
    need(trainer_binding.get("status") == "R1_TRAINER_BOUND_ANALYZER_PENDING"
         and trainer_binding.get("plan_hash") == PLAN_HASH
         and trainer_binding.get("formal_training_authorized") is False
         and trainer_binding.get("analyzer_bound") is False
         and trainer_binding.get("formal_outputs_generated") == 0,
         "Training-side binding unexpectedly grants authority or changed plan")
    trainer_sha = sha(__file__)
    need(trainer_binding["runner_source_sha256"]["A5_R1_formal_trainer.py"] == trainer_sha,
         "Trainer source changed after CPU binding")
    need(release_binding_path is not None, "Final combined formal_run_binding.json is required; standalone training binding is insufficient")
    release_binding_path = Path(release_binding_path)
    need(release_binding_path.resolve(strict=True) == release_binding_path
         and release_binding_path.is_relative_to(ROOT.resolve(strict=True)),
         "Combined release binding must be a canonical file on the bound data disk")
    need(release_binding_path.is_file()
         and not any(p.is_symlink() for p in (release_binding_path, *release_binding_path.parents)),
         "Unsafe/missing final combined formal run binding")
    release_receipt_path = release_binding_path.with_name("formal_run_binding_complete.json")
    need(release_receipt_path.is_file()
         and not any(p.is_symlink() for p in (release_receipt_path, *release_receipt_path.parents)),
         "Combined formal-run completion receipt is missing/unsafe")
    release_receipt = read(release_receipt_path)
    need(release_receipt.get("status") == "R1_FORMAL_IMPLEMENTATION_BOUND_RUN_PENDING"
         and release_receipt.get("plan_hash") == PLAN_HASH
         and release_receipt.get("formal_run_binding_sha256") == sha(release_binding_path),
         "Combined formal-run receipt does not bind its exact authorized JSON bytes")
    release = read(release_binding_path)
    verify_release_binding(release, binding_path, trainer_sha)

    plan_record = read(PLAN_DIR / "plan.json")
    plan = plan_record["plan"]
    f_binding = read(F_RUN / "runtime_binding.json")
    evidence = import_file("_r1_train_evidence", ROOT / "A5_R0_12_evidence.py")
    f_controller = import_file("_r1_train_f_controller", ROOT / "A5_R0_12F_training_preflight.py")
    ctx = evidence.load_bound_plan(PLAN_DIR)
    train_map, _ = f_controller.load_caches(F_RUN, f_binding, evidence)
    order = read(PLAN_DIR / "training_order.json")
    windows = [item for item in order if item["seed"] == seed]
    validate_epoch_orders(order, train_map)
    order_hash = sha(PLAN_DIR / "training_order.json")
    engine, policy_worker, evidence = load_runtime_modules()
    need(sha(ROOT / "A5_R0_12F_runtime.py") == trainer_binding["runner_source_sha256"]["A5_R0_12F_runtime.py"],
         "F runtime changed since training binding")
    need(sha(ROOT / "A5_R0_12E_worker.py") == trainer_binding["runner_source_sha256"]["A5_R0_12E_worker.py"],
         "Strict/math policy helper changed since training binding")

    output.mkdir(parents=True)
    (output / "checkpoints").mkdir()
    report = {"status": "R1_FORMAL_SEED_STARTED", "scope": "Formal training; analyzer/evaluation not included",
              "seed": seed, "plan_hash": PLAN_HASH, "training_binding_sha256": sha(binding_path),
              "formal_run_binding_sha256": sha(release_binding_path), "formal_training_started": False,
              "formal_run_binding_receipt_sha256": sha(release_receipt_path),
              "disk_capacity": disk_capacity,
              "formal_outputs_generated": 0, "numerical_policy": FORMAL_POLICY, "steps": [],
              "adapter_initialization": "Fresh seeded adapter; no engineering adapter reused",
              "checkpoints": [], "resumed_from": None if resume_from is None else str(Path(resume_from).resolve())}
    report_path = output / "training_report.json"
    start = time.monotonic()
    save_new(report_path, report)
    runtime = engine.Runtime(plan, ctx["prior31"], report)
    checkpoint_binding = {"plan_hash": PLAN_HASH, "runtime_sha256": sha(ROOT / "A5_R0_12F_runtime.py"),
                          "trainer_sha256": trainer_sha, "training_binding_sha256": sha(binding_path),
                          "formal_run_binding_sha256": sha(release_binding_path),
                          "analyzer_sha256": release["analyzer_sha256"],
                          "source_guard_sha256": digest(ctx["guard"]),
                          "training_order_sha256": order_hash, "seed": seed,
                          "scope": "FORMAL_TRAINING", "numerical_policy": FORMAL_POLICY,
                          "future_formal_resume_permitted": True}
    report["checkpoint_binding_sha256"] = digest(checkpoint_binding)

    def persist_status():
        report["elapsed_seconds"] = time.monotonic() - start
        temp = report_path.with_name("training_report.json.writing")
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, report_path)

    def save_formal_checkpoint(item):
        cursor = next_cursor(seed, item, order_hash, windows)
        path = output / "checkpoints" / f"update_{item['optimizer_update']:04d}"
        manifest = runtime.save_checkpoint(path, cursor, checkpoint_binding)
        report.setdefault("checkpoints", []).append({
            "update": item["optimizer_update"], "epoch": item["epoch"],
            "path": path.name, "manifest_sha256": sha(path / "checkpoint_complete.json"),
            "files_sha256": manifest["files_sha256"],
        })
        persist_status()

    def interrupted(signum, frame):
        raise RuntimeError("Interrupted; preserve this seed attempt and resume in a new attempt directory")

    old_sigterm = signal.signal(signal.SIGTERM, interrupted)
    try:
        import torch
        with policy_worker.strict_math_policy(torch, report):
            body_failed = False
            try:
                weight_hashes_before = {}
                for name, spec in ctx["prior31"].FILES.items():
                    if name.endswith(".safetensors"):
                        print("[identity/formal_seed_before] full contents: " + name, flush=True)
                        weight_hashes_before[name] = ctx["prior31"].verify_file(
                            ctx["prior31"].MODEL / name, spec)
                need(len(weight_hashes_before) == 2, "Expected both pinned31B weight shards")
                report["base_weight_hashes_before"] = weight_hashes_before
                persist_status()
                if resume_from is None:
                    runtime.load(seed=seed)
                    completed = 0
                else:
                    cursor = runtime.load_checkpoint(resume_from, checkpoint_binding)
                    need(cursor["seed"] == seed and cursor["training_order_sha256"] == order_hash
                         and cursor["scope"] == "FORMAL_TRAINING", "Formal checkpoint cursor differs")
                    completed = cursor["completed_updates"]
                    need(0 < completed < 612,
                         "Cannot resume an incomplete run from a final checkpoint")
                    expected = next_cursor(seed, windows[completed - 1], order_hash, windows)
                    need(cursor == expected, "Formal checkpoint cursor does not match the frozen next update")
                    manifest = read(Path(resume_from) / "checkpoint_complete.json")
                    prior_attempt = Path(resume_from).resolve().parent.parent
                    prior_report = read(prior_attempt / "training_report.json")
                    need(prior_report.get("status") in {"R1_FORMAL_SEED_STARTED", "R1_FORMAL_SEED_STOPPED"}
                         and prior_report.get("seed") == seed
                         and prior_report.get("plan_hash") == PLAN_HASH
                         and prior_report.get("training_binding_sha256") == sha(binding_path)
                         and prior_report.get("formal_run_binding_sha256") == sha(release_binding_path)
                         and prior_report.get("checkpoint_binding_sha256") == digest(checkpoint_binding)
                         and type(prior_report.get("completed_updates")) is int
                         and prior_report.get("completed_updates") >= completed,
                         "Prior seed attempt report does not bind the requested checkpoint")
                    prior_steps = prior_report.get("steps", [])
                    need([item["update"] for item in prior_steps]
                         == list(range(1, len(prior_steps) + 1)) and len(prior_steps) >= completed,
                         "Prior attempt update history is not contiguous through its checkpoint")
                    report["steps"] = list(prior_steps[:completed])
                    report["uncheckpointed_attempt_tail"] = list(prior_steps[completed:])
                    report["checkpoints"] = list(prior_report.get("checkpoints", []))
                    report["resumed_attempt"] = str(prior_attempt)
                    if not any(item.get("update") == completed
                               and item.get("manifest_sha256") == sha(Path(resume_from) / "checkpoint_complete.json")
                               for item in report["checkpoints"]):
                        report["checkpoints"].append({
                            "update": completed, "epoch": windows[completed - 1]["epoch"],
                            "path": str(Path(resume_from).resolve()),
                            "manifest_sha256": sha(Path(resume_from) / "checkpoint_complete.json"),
                            "files_sha256": manifest["files_sha256"], "source_attempt": True,
                        })
                for item in windows:
                    update = item["optimizer_update"]
                    if update <= completed:
                        continue
                    ids = item["trace_ids"]
                    batch = [train_map[trace_id] for trace_id in ids]
                    report["formal_training_started"] = True
                    result = runtime.train_window(batch, update)
                    need(result["microbatch_count"] == item["microbatch_count"]
                         and len(result["trace_ids"]) == len(ids)
                         and result["trace_ids"] == ids,
                         "Executed window differs from frozen training order")
                    result.update(seed=seed, epoch=item["epoch"], epoch_end=item["epoch_end"])
                    report["steps"].append(result)
                    report["completed_updates"] = update
                    if checkpoints_after_update(update):
                        save_formal_checkpoint(item)
                    if update % 10 == 0 or item["epoch_end"]:
                        persist_status()
                need(report.get("completed_updates") == 612, "Formal seed did not reach prescribed update612")
                need(report["checkpoints"][-1]["update"] == 612, "Final checkpoint is not epoch3/update612")
            except BaseException as exc:
                body_failed = True
                report["failure_before_cleanup"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
                raise
            finally:
                # Release before the strict/math policy context exits, even on a failure.
                if runtime.model is not None:
                    try:
                        runtime.release()
                    except BaseException as cleanup_error:
                        report["cleanup_error"] = {"type": type(cleanup_error).__name__,
                                                   "message": str(cleanup_error)}
                        if not body_failed:
                            raise
            weight_hashes_after = {}
            for name, spec in ctx["prior31"].FILES.items():
                if name.endswith(".safetensors"):
                    print("[identity/formal_seed_after] full contents: " + name, flush=True)
                    weight_hashes_after[name] = ctx["prior31"].verify_file(
                        ctx["prior31"].MODEL / name, spec)
            report["base_weight_hashes_after"] = weight_hashes_after
            persist_status()
            need(weight_hashes_after == weight_hashes_before,
                 "Pinned base model weights changed during formal training")
            evidence.recheck_guard(ctx["guard"])
            need(sha(ROOT / "A5_R0_12F_runtime.py") == checkpoint_binding["runtime_sha256"],
                 "F runtime changed during formal training")
            need(implementation_hashes() == trainer_binding["runner_source_sha256"],
                 "A bound trainer/runtime/helper source changed during formal training")
            report.update(status="R1_FORMAL_SEED_TRAINED_FINAL_EPOCH3", stage="complete",
                          final_checkpoint="checkpoints/update_0612", formal_outputs_generated=0,
                          base_weight_hashes_before=weight_hashes_before,
                          base_weight_hashes_after=weight_hashes_after)
    except BaseException as exc:
        report.update(status="R1_FORMAL_SEED_STOPPED", error_type=type(exc).__name__, error=str(exc))
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        persist_status()
    completion = {"status": report["status"], "seed": seed, "plan_hash": PLAN_HASH,
                  "training_binding_sha256": sha(binding_path), "formal_run_binding_sha256": sha(release_binding_path),
                  "formal_outputs_generated": 0,
                  "files_sha256": {p.relative_to(output).as_posix(): sha(p)
                                   for p in sorted(output.rglob("*")) if p.is_file()
                                   and p.name != "training_complete.json"}}
    save_new(output / "training_complete.json", completion)
    print("R1 formal seed complete:", report["status"], "seed:", seed, flush=True)
    print("Final prescribed checkpoint:", output / "checkpoints/update_0612", flush=True)


def check_disk_capacity():
    required = CHECKPOINT_COUNT * CHECKPOINT_ESTIMATE_BYTES + DISK_RESERVE_BYTES
    free = shutil.disk_usage(ROOT).free
    need(free >= required,
         f"Need {required} free bytes for all frozen checkpoints plus reserve; found {free}")
    return {"free_bytes_before_training": free, "required_bytes": required,
            "checkpoint_count": CHECKPOINT_COUNT,
            "estimated_bytes_per_checkpoint": CHECKPOINT_ESTIMATE_BYTES,
            "reserve_bytes": DISK_RESERVE_BYTES,
            "capacity_estimate_not_exact": True}


def train_seed(seed, output, *, resume_from=None, release_binding_path=None):
    """Acquire the shared GPU lock, pin offline env, then run the gated worker."""
    need(sys.platform == "linux" and Path(sys.prefix).resolve() == ENV.resolve(strict=True),
         "Run actual model runtime only in the pinned Linux revision environment")
    need(not any(p.is_symlink() for p in (GPU_LOCK, *GPU_LOCK.parents)),
         "Unsafe global GPU lock path")
    check_disk_capacity()
    import fcntl
    with GPU_LOCK.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another bound GPU task holds the global lock; do not launch duplicate training") from error
        os.environ.update({
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "USE_HUB_KERNELS": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        })
        # Repeat under lock in case unrelated disk writers consumed space while waiting.
        disk = check_disk_capacity()
        _train_seed_locked(seed, output, resume_from=resume_from,
                           release_binding_path=release_binding_path,
                           disk_capacity=disk)


def self_test():
    need([checkpoints_after_update(i) for i in (100, 200, 204, 300, 400, 408, 500, 600, 612)]
         == [True] * 9, "Checkpoint schedule fixture")
    need(not checkpoints_after_update(101) and not checkpoints_after_update(203)
         and not checkpoints_after_update(611), "Unexpected checkpoint boundary")
    order = []
    for epoch in (1, 2, 3):
        for within in range(1, 205):
            global_update = (epoch - 1) * 204 + within
            ids = ["a", "b"] if within == 204 else [f"t{global_update}_{i}" for i in range(8)]
            order.append({"optimizer_update": global_update, "epoch": epoch, "trace_ids": ids})
    cur = next_cursor(101, order[99], "a" * 64, order)
    need(cur["completed_updates"] == 100 and cur["next_update"] == 101
         and cur["next_epoch"] == 1 and cur["next_trace_ids"] == order[100]["trace_ids"],
         "Checkpoint cursor fixture")
    last = next_cursor(103, order[-1], "b" * 64, order)
    need(last["completed_updates"] == 612 and last["next_update"] == 613 and last["next_epoch"] is None,
         "Final cursor fixture")
    need("formal_training_authorized" not in FORMAL_POLICY
         and FORMAL_POLICY["plan_scientific_recipe_unchanged"] is True,
         "Training-side binding must not grant its own final authorization")
    print("R1 TRAINER SELF-TEST PASS (constructed CPU cases only)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--bind-training", action="store_true")
    parser.add_argument("--train-seed", type=int, choices=(101, 102, 103))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--formal-run-binding", type=Path)
    parser.add_argument("--bind-output", type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    self_test()
    if args.self_test:
        return
    if args.bind_training:
        need(args.bind_output is not None, "--bind-training requires a new --bind-output path")
        bind_dir, bound, bound_hash = verify_sources_and_bind(args.bind_output)
        print("R1_TRAINER_BOUND_ANALYZER_PENDING")
        print("Training-side binding:", bind_dir / "training_binding.json")
        print("Binding SHA256:", bound_hash)
        print("Formal training authorized: NO")
        print("Formal outputs generated: 0")
        return
    if args.train_seed is not None:
        need(args.output_dir is not None and args.formal_run_binding is not None,
             "--train-seed requires --output-dir and --formal-run-binding")
        train_seed(args.train_seed, args.output_dir, resume_from=args.resume_from,
                   release_binding_path=args.formal_run_binding)
        return
    parser.error("Use --self-test, --bind-training, or --train-seed with a final combined release binding")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("R1_TRAINER_STOPPED:", type(error).__name__, str(error), file=sys.stderr, flush=True)
        print("No fallback, plan change, or automatic formal-training permission was applied.", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
