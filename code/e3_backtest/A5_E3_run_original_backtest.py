"""E3 original-task exploratory backtest: freeze, resume, analyze.

Native generation only. No D/Q4 on original non-quartet inputs.
All accuracy denominators retain failed/unscorable outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PLAN_HASH = (
    "9639a355bce819bf05e701fca3744ca6fbb83beca778bf5ec04c229735faed08"
)
MODELS = ("seed44", "seed46")
CONDITIONS = ("clean", "target_off")
SPLITS = ("test_id", "test_family_ood", "test_length_ood")
METRICS = (
    "StrictEM", "SemV", "SemR", "FR", "FA",
    "unscored_validity", "unusable_records",
    "correct_records_wrong_judgment",
    "correct_records_unscored_judgment",
    "first_invalid_step_accuracy_on_invalid",
    "pair_complete_accuracy",
)
REPLICATES = 20000
BOOT_SEED = 2026111203


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(stable(value).encode("utf-8")).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_context(preflight):
    path = HERE / "A5_E3_runtime_preflight.py"
    spec = importlib.util.spec_from_file_location("e3_native_preflight", path)
    pre = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pre
    spec.loader.exec_module(pre)
    h = pre.helpers()
    binding, binding_hash, plan, rows, refs, smoke = pre.check_binding(
        preflight, h
    )
    summary = read(preflight / "summary.json")
    need(binding["plan_hash"] == PLAN_HASH, "Unexpected E3 plan hash")
    need(
        summary["status"] == "PREFLIGHT_PASS_FULL_RUNNER_PENDING",
        "Runtime preflight has not passed",
    )
    need(summary["binding_hash"] == binding_hash, "Preflight binding mismatch")
    need(summary["full_backtest_outputs"] == 0, "Unexpected preflight scope")
    for model_id in MODELS:
        report = summary["models"][model_id]
        need(
            report["technical_pass"]
            and report["historical_exact_match_count"] == 12
            and report["all_scalings_restored"],
            "Incomplete runtime checks: " + model_id,
        )
        done = read(preflight / model_id / "complete.json")
        need(done["binding_hash"] == binding_hash, "Worker binding mismatch")
        for relative, expected in done["files_sha256"].items():
            need(
                sha(preflight / model_id / relative) == expected,
                "Preflight output changed: " + relative,
            )
    tokens = read(preflight / "tokenization.json")["inputs"]
    need(
        len(tokens) == 1560
        and [r["trace_id"] for r in tokens]
        == [r["trace_id"] for r in rows],
        "Token/input coverage or ordering changed",
    )
    return SimpleNamespace(
        pre=pre, h=h, binding=binding, plan=plan, rows=rows,
        refs=refs, smoke=smoke, tokens=tokens, preflight=preflight,
    )


def normalized_key(key):
    return "".join(ch.lower() for ch in key if ch.isalnum())


def reference_metadata(ref):
    """Read prepared metadata; never infer ACK from the rule table."""
    values = {normalized_key(k): v for k, v in ref.items()}

    def candidates(names):
        return [values[normalized_key(n)] for n in names
                if normalized_key(n) in values]

    event_values = candidates(("events", "trace_events", "input_events"))
    events = None
    if event_values:
        need(
            all(isinstance(x, list) and all(type(e) is str for e in x)
                for x in event_values),
            "Unsupported prepared event-list metadata",
        )
        need(all(x == event_values[0] for x in event_values),
             "Conflicting prepared event lists")
        events = event_values[0]

    lengths = candidates(("trace_length", "n_events", "num_events"))
    if events is not None:
        lengths.append(len(events))
    if ref["label"]["is_valid"]:
        lengths.append(len(ref["label"]["state_changes"]))
    need(
        lengths and all(type(n) is int and n >= 1 for n in lengths),
        "Missing/invalid prepared trace_length metadata: " + ref["trace_id"],
    )
    need(len(set(lengths)) == 1, "Conflicting trace lengths")

    ack_values = candidates((
        "contains_ack", "has_ack", "gold_contains_ack", "gold_has_ack",
        "contains_ack_event", "has_ack_event", "ack_present",
        "trace_contains_ack",
    ))
    if events is not None:
        ack_values.append("ACK" in events)
    need(
        ack_values and all(type(v) is bool for v in ack_values),
        "Missing Boolean ACK metadata: " + ref["trace_id"]
        + "; no GPU inference has been authorized by this freeze",
    )
    need(len(set(ack_values)) == 1, "Conflicting ACK metadata")
    return {
        "trace_length": lengths[0],
        "contains_ACK": ack_values[0],
        # Used only in gold-valid descriptive slices.
        "valid_self_loops": sum(
            x["from"] == x["to"] for x in ref["label"]["state_changes"]
        ) if ref["label"]["is_valid"] else None,
    }


def definitions():
    return {
        "stage": "E3_original_task_exploratory_backtest",
        "plan_hash": PLAN_HASH,
        "models": list(MODELS),
        "conditions": list(CONDITIONS),
        "outputs": 6240,
        "Length": "Derived from Family; no additional generation",
        "comparison": "target_off minus clean",
        "StrictEM": "Frozen E0.2b complete_correct",
        "SemV": "Frozen E1 semantic validity_correct",
        "SemR": "Frozen E1 semantic records_correct",
        "FR_FA": "Semantic flags; all gold-valid/gold-invalid denominators",
        "missing": "Retained in every applicable denominator",
        "invalid_step": "Frozen strict invalid_step_correct; all gold-invalid",
        "pair_complete": "Both members StrictEM correct; all complete pairs",
        "record_judgment_disagreement": (
            "Semantic records correct and scorable validity wrong; "
            "unscorable validity reported separately"
        ),
        "transition_states": {
            "StrictEM": "C=complete_correct; U=typed schema invalid; else W",
            "SemV": "C=validity_correct; U=validity_unscored; else W",
            "SemR": "C=records_correct; U=records_unusable; else W",
        },
        "statistics": {
            "unit": "protocol_id within split",
            "estimator": "Pooled sample/pair rates; protocol cluster bootstrap",
            "paired": "Same protocol resample for clean and target_off",
            "replicates": REPLICATES,
            "seed": BOOT_SEED,
            "interval": "Exploratory 95% percentile; no confirmatory claims",
        },
        "slices": (
            "Point estimates only: nested Length; gold-valid ACK present/"
            "absent; gold-valid self-loop count; trace length"
        ),
    }


def rate_flags(scores, label):
    strict, sem = scores["strict"], scores["semantic"]
    valid = label["is_valid"]
    return {
        "StrictEM": (strict["complete_correct"], 1),
        "SemV": (sem["validity_correct"], 1),
        "SemR": (sem["records_correct"], 1),
        "FR": (sem["false_rejection"], int(valid)),
        "FA": (sem["false_acceptance"], int(not valid)),
        "unscored_validity": (sem["validity_unscored"], 1),
        "unusable_records": (sem["records_unusable"], 1),
        "correct_records_wrong_judgment": (
            sem["records_correct"] and not sem["validity_unscored"]
            and not sem["validity_correct"], 1
        ),
        "correct_records_unscored_judgment": (
            sem["records_correct"] and sem["validity_unscored"], 1
        ),
        "first_invalid_step_accuracy_on_invalid": (
            strict["invalid_step_correct"] and not valid, int(not valid)
        ),
    }


def transition_state(scores, metric):
    strict, sem = scores["strict"], scores["semantic"]
    if metric == "StrictEM":
        return "C" if strict["complete_correct"] else (
            "U" if not strict["typed_schema_valid"] else "W"
        )
    if metric == "SemV":
        return "C" if sem["validity_correct"] else (
            "U" if sem["validity_unscored"] else "W"
        )
    return "C" if sem["records_correct"] else (
        "U" if sem["records_unusable"] else "W"
    )


def aggregate(rows, results, refs, require_complete_pairs=True):
    import numpy as np
    protocols = sorted({r["protocol_id"] for r in rows})
    index = {p: i for i, p in enumerate(protocols)}
    array = np.zeros((len(protocols), len(METRICS), 2), dtype=np.int64)
    pairs = defaultdict(list)
    for row in rows:
        tid = row["trace_id"]
        flags = rate_flags(results[tid]["scores"], refs[tid]["label"])
        for j, metric in enumerate(METRICS[:-1]):
            numerator, denominator = flags[metric]
            array[index[row["protocol_id"]], j] += (
                int(numerator), int(denominator)
            )
        pairs[(row["protocol_id"], row["pair_id"])].append(tid)
    for (protocol, _), tids in pairs.items():
        complete = len(tids) == 2 and {
            refs[t]["label"]["is_valid"] for t in tids
        } == {True, False}
        if require_complete_pairs:
            need(complete, "Incomplete or noncomplementary pair")
        if complete:
            correct = all(
                results[t]["scores"]["strict"]["complete_correct"] for t in tids
            )
            array[index[protocol], -1] += (int(correct), 1)
    return protocols, array


def points(array):
    sums = array.sum(axis=0)
    return {
        metric: {
            "numerator": int(sums[j, 0]),
            "denominator": int(sums[j, 1]),
            "percent": (
                float(100 * sums[j, 0] / sums[j, 1])
                if sums[j, 1] else None
            ),
        }
        for j, metric in enumerate(METRICS)
    }


def paired_intervals(clean, off, replicates=REPLICATES, seed=BOOT_SEED):
    import numpy as np
    need(clean.shape == off.shape and len(clean) > 0,
         "Unpaired protocol arrays")
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, replicates, 256):
        size = min(256, replicates - start)
        indices = rng.integers(0, len(clean), size=(size, len(clean)))
        c = clean[indices].sum(axis=1)
        o = off[indices].sum(axis=1)
        need((c[:, :, 1] > 0).all() and (o[:, :, 1] > 0).all(),
             "Zero bootstrap denominator; do not silently drop replicates")
        draws.append(100 * (
            o[:, :, 0] / o[:, :, 1] - c[:, :, 0] / c[:, :, 1]
        ))
    values = np.concatenate(draws)
    need(np.isfinite(values).all(), "Nonfinite bootstrap result")
    cp, op = points(clean), points(off)
    return {
        metric: {
            "delta_pp": op[metric]["percent"] - cp[metric]["percent"],
            "interval_95_pp": [
                float(x) for x in np.quantile(values[:, j], [0.025, 0.975])
            ],
        }
        for j, metric in enumerate(METRICS)
    }


def self_tests(c):
    rows, refs, good, missing = [], {}, {}, {}
    original = {
        "messages": [
            {"role": "system", "content": "test"},
            {"role": "user", "content": "PROTOCOL:\ninitial_state: S0\n"},
        ]
    }
    for p in range(3):
        for valid in (True, False):
            tid = f"p{p}_{valid}"
            label = {
                "is_valid": valid,
                "state_changes": (
                    [{"step": 1, "from": "S0", "to": "S1"}] if valid else []
                ),
                "first_invalid_step": None if valid else 1,
            }
            row = {
                "trace_id": tid, "protocol_id": f"p{p}", "pair_id": f"pair{p}"
            }
            rows.append(row)
            refs[tid] = {"label": label}
            for destination, raw in (
                (good, json.dumps(label)), (missing, "{}")
            ):
                destination[tid] = {
                    "scores": c.pre.score_smoke(
                        {"raw_prediction": raw}, refs[tid], original, c.h
                    )
                }
    _, a = aggregate(rows, good, refs)
    _, z = aggregate(rows, missing, refs)
    ap, zp = points(a), points(z)
    need(ap["StrictEM"]["percent"] == 100, "Correct scoring fixture failed")
    need(ap["pair_complete_accuracy"]["percent"] == 100, "Pair fixture failed")
    need(zp["StrictEM"]["denominator"] == 6, "Missing outputs were dropped")
    need(zp["unscored_validity"]["percent"] == 100, "Unscored fixture failed")
    need(zp["FR"]["numerator"] == zp["FA"]["numerator"] == 0,
         "Unscored outputs incorrectly counted as FR/FA")
    equal = paired_intervals(a, a, 128)
    need(all(v["interval_95_pp"] == [0.0, 0.0] for v in equal.values()),
         "Paired zero-effect fixture failed")
    difference = paired_intervals(a, z, 128)
    need(difference["StrictEM"]["interval_95_pp"] == [-100.0, -100.0],
         "Effect direction fixture failed")
    need(transition_state(next(iter(missing.values()))["scores"], "SemV") == "U",
         "Unscored transition fixture failed")
    print("E3 CPU scoring/denominator/pair/bootstrap self-tests: PASS",
          flush=True)


def freeze(args):
    import numpy as np
    c = load_context(args.preflight_dir.resolve())
    self_tests(c)
    metadata = {
        tid: reference_metadata({"trace_id": tid, **ref})
        for tid, ref in c.refs.items()
    }
    out = args.output_dir.resolve()
    need(not out.exists(), "Output directory already exists; use --run to resume")
    preflight_files = {
        str(p.relative_to(c.preflight)): sha(p)
        for p in c.preflight.rglob("*.json")
    }
    cfg = {
        "definitions": definitions(),
        "preflight_dir": str(c.preflight),
        "output_dir": str(out),
        "script_sha256": sha(__file__),
        "preflight_files_sha256": preflight_files,
        "analysis_environment": {
            "python": platform.python_version(), "numpy": np.__version__
        },
        "metadata": metadata,
        "ready_to_start_full_inference": True,
    }
    out.mkdir(parents=True)
    c.h.d.old.atomic_json(
        out / "run_config.json",
        {"configuration": cfg, "config_hash": digest(cfg)},
    )
    print("E3_RUNNER_AND_ANALYZER_BOUND", flush=True)
    print("config_hash:", digest(cfg), flush=True)
    print("6240 native outputs; Length derived; no GPU inference run.", flush=True)
    print("Saved:", out / "run_config.json", flush=True)


def bound(args):
    import numpy as np
    out = args.output_dir.resolve()
    envelope = read(out / "run_config.json")
    cfg = envelope["configuration"]
    config_hash = digest(cfg)
    need(config_hash == envelope["config_hash"], "Run configuration changed")
    need(cfg["script_sha256"] == sha(__file__), "Runner/analyzer code changed")
    need(cfg["definitions"] == definitions(), "Analysis definitions changed")
    need(cfg["output_dir"] == str(out), "Bound output path changed")
    need(cfg["analysis_environment"] == {
        "python": platform.python_version(), "numpy": np.__version__
    }, "Analysis environment changed")
    pf = Path(cfg["preflight_dir"])
    for relative, expected in cfg["preflight_files_sha256"].items():
        need(sha(pf / relative) == expected, "Bound preflight file changed")
    c = load_context(pf)
    c.out, c.cfg, c.config_hash = out, cfg, config_hash
    return c


def verify_base(c):
    stats = {}
    runtime = c.plan["runtime_identity_from_E2"]
    for i, (name, expected) in enumerate(runtime["base_weights"].items(), 1):
        path = Path(runtime["model_path"]) / name
        before = path.stat()
        print(f"Checking base content {i}/5: {name}", flush=True)
        need(sha(path) == expected["sha256"], "Base content changed: " + name)
        after = path.stat()
        need((before.st_size, before.st_mtime_ns)
             == (after.st_size, after.st_mtime_ns),
             "Base changed while hashing")
        stats[name] = {"bytes": after.st_size, "mtime_ns": after.st_mtime_ns}
    return stats


def check_base_stats(c, stats):
    root = Path(c.plan["runtime_identity_from_E2"]["model_path"])
    for name, expected in stats.items():
        actual = (root / name).stat()
        need((actual.st_size, actual.st_mtime_ns)
             == (expected["bytes"], expected["mtime_ns"]),
             "Base changed during this invocation")


def sample_identity(c, model_id, condition, row, token):
    return {
        "config_hash": c.config_hash,
        "model_id": model_id,
        "condition": condition,
        "trace_id": row["trace_id"],
        "split": row["split"],
        "input_ids_sha256": token["input_ids_sha256"],
    }


def validate_saved(c, value, model_id, condition, row, token):
    need(value["identity"] == sample_identity(
        c, model_id, condition, row, token
    ), "Saved sample identity mismatch")
    result = value["result"]
    need(result["trace_id"] == row["trace_id"], "Saved trace mismatch")
    need(result["input_ids_sha256"] == token["input_ids_sha256"],
         "Saved prompt-token hash mismatch")
    ids = result["generated_ids"]
    need(isinstance(ids, list) and 1 <= len(ids) <= 256
         and all(type(x) is int and x >= 0 for x in ids),
         "Invalid saved token sequence")
    need(result["generated_token_count"] == len(ids)
         and result["hit_max_new_tokens"] == (len(ids) >= 256),
         "Saved token budget metadata mismatch")
    rescored = c.pre.score_smoke(
        result, c.refs[row["trace_id"]], row, c.h
    )
    need(stable(rescored) == stable(value["scores"]), "Saved scoring drift")
    return value


def job_results(c, model_id, condition):
    folder = c.out / model_id / condition
    done = read(folder / "complete.json")
    need(done["config_hash"] == c.config_hash and done["count"] == 1560,
         "Incomplete or differently bound job")
    expected_names = {f"{i:04d}.json" for i in range(1560)}
    need(set(done["files_sha256"]) == expected_names, "Incomplete job manifest")
    need({p.name for p in (folder / "samples").glob("*.json")} == expected_names,
         "Unexpected/missing sample files")
    results = {}
    for i, (row, token) in enumerate(zip(c.rows, c.tokens)):
        name = f"{i:04d}.json"
        path = folder / "samples" / name
        need(sha(path) == done["files_sha256"][name], "Completed output changed")
        results[row["trace_id"]] = validate_saved(
            c, read(path), model_id, condition, row, token
        )
    return results


def runtime_replay(c, model_id, model, tokenizer, entries, device, torch, folder):
    tid = c.smoke[0]["trace_id"]
    token = next(x for x in c.tokens if x["trace_id"] == tid)
    targets = [x for x in entries
               if (x["layer"], x["projection"]) == (18, "o_proj")]
    need(len(targets) == 1, "Expected exactly one target projection")
    target = targets[0]
    observations = {}
    for phase in ("clean", "target_off", "restored"):
        condition = c.pre.condition_for(phase)
        with c.h.confirm.intervention(entries, condition, c.h):
            with c.h.confirm.observed_scaling(entries, condition) as observer:
                with c.pre.effective_update_probe(target, torch) as effect:
                    result = c.pre.generate_native(
                        model, tokenizer, token, device, torch
                    )
        c.h.scan.assert_scales(entries)
        need(set(observer) == {target["name"]}, "Wrong observed module")
        calls = observer[target["name"]]
        need(calls["full_sequence_calls"] > 0
             and calls["cached_single_token_calls"] > 0,
             "Missing prefill/cached scaling observation")
        if phase == "target_off":
            need(effect.get("output_equals_base") is True,
                 "Target-off must retain exactly the base projection")
        else:
            need(effect.get("max_abs_adapter_effect", 0) > 0,
                 "Active target update was not observed")
        old_phase = "target_off" if phase == "target_off" else "clean"
        expected = read(
            c.preflight / model_id / old_phase / "00.json"
        )["result"]
        need(result["trace_id"] == expected["trace_id"]
             and result["generated_ids"] == expected["generated_ids"]
             and result["raw_prediction"] == expected["raw_prediction"],
             "Fresh replay differs from passed preflight: " + phase)
        observations[phase] = {
            "result": result, "observer": observer, "effect": effect
        }
    c.h.d.old.atomic_json(folder / "runtime_replay.json", observations)


def worker(args):
    c = bound(args)
    launch = read(args.launch_file)
    need(launch["config_hash"] == c.config_hash, "Launch binding differs")
    lock = Path(tempfile.gettempdir()) / "a5_e3_cuda0_runtime_preflight.lock"
    with c.h.d.old.process_lock(lock):
        check_base_stats(c, launch["base_stats"])
        model_id = args.worker
        work = Path(tempfile.mkdtemp(
            prefix=model_id + "_", dir=c.out / "invocations"
        ))
        runtime = deepcopy(c.plan["runtime_identity_from_E2"])
        for name, current in launch["base_stats"].items():
            runtime["base_weights"][name].update(current)
        model, tokenizer, entries, device, torch = c.h.confirm.load_model(
            runtime, model_id, work, c.h
        )
        fresh = c.pre.tokenize(tokenizer, c.rows, c.refs)
        need(stable(fresh) == stable(c.tokens), "Actual tokenization changed")
        runtime_replay(
            c, model_id, model, tokenizer, entries, device, torch, work
        )
        for condition in CONDITIONS:
            folder = c.out / model_id / condition
            samples = folder / "samples"
            samples.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                job_results(c, model_id, condition)
                print(f"[{model_id}/{condition}] completed job verified; skip",
                      flush=True)
                continue
            allowed = {f"{i:04d}.json" for i in range(1560)}
            need({p.name for p in samples.glob("*.json")} <= allowed,
                 "Unexpected partial output files")
            new_count = 0
            cond = c.pre.condition_for(condition)
            with c.h.confirm.intervention(entries, cond, c.h):
                with c.h.confirm.observed_scaling(entries, cond) as observer:
                    for i, (row, token) in enumerate(zip(c.rows, c.tokens)):
                        path = samples / f"{i:04d}.json"
                        if path.exists():
                            saved = validate_saved(
                                c, read(path), model_id, condition, row, token
                            )
                            need(
                                tokenizer.decode(
                                    saved["result"]["generated_ids"],
                                    skip_special_tokens=True
                                ).strip() == saved["result"]["raw_prediction"],
                                "Saved raw output/token mismatch",
                            )
                        else:
                            result = c.pre.generate_native(
                                model, tokenizer, token, device, torch
                            )
                            # Token-limit hits remain in the analysis denominator.
                            saved = {
                                "identity": sample_identity(
                                    c, model_id, condition, row, token
                                ),
                                "result": result,
                                "scores": c.pre.score_smoke(
                                    result, c.refs[row["trace_id"]], row, c.h
                                ),
                            }
                            validate_saved(
                                c, saved, model_id, condition, row, token
                            )
                            c.h.d.old.atomic_json(path, saved)
                            new_count += 1
                        if (i + 1) % 16 == 0 or i == 1559:
                            print(
                                f"[{model_id}/{condition}] {i+1}/1560 "
                                f"new_this_attempt={new_count}", flush=True
                            )
            c.h.scan.assert_scales(entries)
            if new_count:
                need(len(observer) == 1, "Target observer coverage mismatch")
                calls = next(iter(observer.values()))
                need(calls["full_sequence_calls"] >= new_count
                     and calls["cached_single_token_calls"] > 0,
                     "Missing live intervention observations")
            manifest = {
                name: sha(samples / name) for name in sorted(allowed)
            }
            c.h.d.old.atomic_json(folder / "complete.json", {
                "config_hash": c.config_hash, "count": 1560,
                "files_sha256": manifest,
                "observer_this_attempt": observer,
                "new_this_attempt": new_count,
                "scalings_restored": True,
            })
            job_results(c, model_id, condition)
        check_base_stats(c, launch["base_stats"])
        # Recheck small source files, adapters, prepared data and code.
        bound(args)
        print(f"[{model_id}] COMPLETE", flush=True)


def analyze(c):
    self_tests(c)
    length_ids = set(read(
        Path(c.binding["prepare_dir"]) / "length_slice_ids.json"
    ))
    all_results = {
        m: {condition: job_results(c, m, condition)
            for condition in CONDITIONS}
        for m in MODELS
    }
    report = {
        "config_hash": c.config_hash,
        "scope": "Exploratory original-task backtest; not E2 confirmation",
        "definitions": definitions(),
        "generated_outputs": 6240,
        "additional_length_generation": 0,
        "results": {},
        "descriptive_slices": {},
    }
    cases = []
    lines = [
        "=== E3 ORIGINAL-TASK EXPLORATORY BACKTEST ===",
        "Complete: 2 models x 2 conditions x 1560 inputs = 6240 outputs.",
        "Length is a nested Family slice; counts must not be added.",
        "Delta = target_off - clean; exploratory protocol-paired 95% intervals.",
        "No D/Q4 and no confirmatory significance claims.",
    ]
    for model_id in MODELS:
        report["results"][model_id] = {}
        report["descriptive_slices"][model_id] = {}
        result = all_results[model_id]
        for split_number, split in enumerate(SPLITS):
            rows = [
                r for r in c.rows
                if (r["trace_id"] in length_ids if split == "test_length_ood"
                    else r["split"] == split)
            ]
            expected = {"test_id": 360, "test_family_ood": 1200,
                        "test_length_ood": 220}[split]
            need(len(rows) == expected, "Split/slice coverage mismatch")
            pc, clean = aggregate(rows, result["clean"], c.refs)
            po, off = aggregate(rows, result["target_off"], c.refs)
            need(pc == po, "Protocol pairing mismatch")
            cp, op = points(clean), points(off)
            intervals = paired_intervals(
                clean, off, seed=BOOT_SEED + split_number
            )
            transitions = {}
            for metric in ("StrictEM", "SemV", "SemR"):
                counts = Counter(
                    transition_state(
                        result["clean"][r["trace_id"]]["scores"], metric
                    ) + "->" + transition_state(
                        result["target_off"][r["trace_id"]]["scores"], metric
                    ) for r in rows
                )
                transitions[metric] = {
                    "count": len(rows),
                    "all_transitions": dict(sorted(counts.items())),
                    "correct_to_wrong": counts["C->W"],
                    "wrong_to_correct": counts["W->C"],
                    "unscored_to_correct": counts["U->C"],
                    "correct_to_unscored": counts["C->U"],
                }
            historical = {
                r["trace_id"]: r for r in c.pre.read_rows(
                    c.plan["source_files"][
                        model_id + "/historical_" + split
                    ]["path"]
                )
            }
            historical_matches = sum(
                historical[r["trace_id"]]["raw_prediction"]
                == result["clean"][r["trace_id"]]["result"]["raw_prediction"]
                for r in rows
            )
            budget_hits = {
                condition: sum(
                    result[condition][r["trace_id"]]["result"][
                        "hit_max_new_tokens"
                    ] for r in rows
                ) for condition in CONDITIONS
            }
            report["results"][model_id][split] = {
                "count": len(rows), "protocols": len(pc),
                "clean": cp, "target_off": op,
                "deltas": intervals, "transitions": transitions,
                "historical_clean_raw_matches": historical_matches,
                "historical_total": len(rows),
                "token_limit_hits": budget_hits,
            }
            lines.append(
                f"\n{model_id} {split}: n={len(rows)} protocols={len(pc)} "
                f"historical_clean={historical_matches}/{len(rows)}"
            )
            for metric in ("StrictEM", "SemV", "SemR", "FR", "FA"):
                item = intervals[metric]
                lo, hi = item["interval_95_pp"]
                lines.append(
                    f"  {metric}: {cp[metric]['percent']:.4f} -> "
                    f"{op[metric]['percent']:.4f}; "
                    f"delta={item['delta_pp']:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}] pp"
                )
            # Point-only slices; Length has its own paired analysis above.
            if split != "test_length_ood":
                groups = defaultdict(list)
                for row in rows:
                    tid = row["trace_id"]
                    meta = c.cfg["metadata"][tid]
                    groups["trace_length=" + str(meta["trace_length"])].append(row)
                    if c.refs[tid]["label"]["is_valid"]:
                        groups[
                            "gold_valid_ACK=" + str(meta["contains_ACK"])
                        ].append(row)
                        groups[
                            "gold_valid_self_loops="
                            + str(meta["valid_self_loops"])
                        ].append(row)
                slices = {}
                for name, subset in sorted(groups.items()):
                    slices[name] = {
                        "count": len(subset),
                        **{
                            condition: points(aggregate(
                                subset, result[condition], c.refs,
                                require_complete_pairs=False
                            )[1]) for condition in CONDITIONS
                        },
                    }
                report["descriptive_slices"][model_id][split] = slices

        # Store changed/error cases once; do not duplicate nested Length cases.
        for row in c.rows:
            tid = row["trace_id"]
            a, b = result["clean"][tid], result["target_off"][tid]
            if (
                a["result"]["raw_prediction"] != b["result"]["raw_prediction"]
                or not a["scores"]["strict"]["complete_correct"]
                or not b["scores"]["strict"]["complete_correct"]
            ):
                cases.append({
                    "model_id": model_id, **row,
                    "reference": c.refs[tid],
                    "nested_length": tid in length_ids,
                    "clean": a, "target_off": b,
                })

    report["status"] = "E3_FULL_BACKTEST_ANALYZED"
    c.h.d.old.atomic_json(c.out / "analysis.json", report)
    c.h.d.old.atomic_json(c.out / "changed_and_error_cases.json", cases)
    lines += [
        "\nE3_FULL_BACKTEST_ANALYZED",
        "All failed/unscorable outputs retained in fixed denominators.",
        "Full diagnostics/slices/transitions: analysis.json",
        "Cases: changed_and_error_cases.json",
        "Scope: two fixed checkpoints and previously studied original tests.",
    ]
    (c.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def run(args):
    need(os.name == "posix", "Full inference must run on the Linux GPU host")
    c = bound(args)
    with c.h.d.old.process_lock(c.out / "controller.lock"):
        self_tests(c)
        (c.out / "invocations").mkdir(exist_ok=True)
        launch_dir = Path(tempfile.mkdtemp(
            prefix="launch_", dir=c.out / "invocations"
        ))
        stats = verify_base(c)
        launch_file = launch_dir / "launch.json"
        c.h.d.old.atomic_json(launch_file, {
            "config_hash": c.config_hash,
            "base_stats": stats,
            "started_at_unix": time.time(),
        })
        for model_id in MODELS:
            complete = all(
                (c.out / model_id / condition / "complete.json").exists()
                for condition in CONDITIONS
            )
            if complete:
                for condition in CONDITIONS:
                    job_results(c, model_id, condition)
                print(model_id + ": both completed jobs verified; skip GPU",
                      flush=True)
                continue
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--output-dir", str(c.out), "--worker", model_id,
                "--launch-file", str(launch_file),
            ]
            completed = subprocess.run(command)
            need(completed.returncode == 0,
                 "Worker stopped: " + model_id
                 + ". Completed sample files are preserved; inspect log.")
        check_base_stats(c, stats)
        c = bound(args)
        analyze(c)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--analyze", action="store_true")
    parser.add_argument("--preflight-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--launch-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        need(args.launch_file is not None, "Worker requires launch binding")
        worker(args)
    elif args.freeze:
        need(args.preflight_dir is not None, "--preflight-dir is required")
        freeze(args)
    elif args.run:
        run(args)
    elif args.analyze:
        c = bound(args)
        with c.h.d.old.process_lock(c.out / "controller.lock"):
            analyze(c)
    else:
        parser.error("Choose --freeze, --run or --analyze")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)