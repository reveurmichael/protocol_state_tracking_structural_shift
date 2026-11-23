"""E0.3 v2 engineering checks on four existing test-ID samples (one GPU).

No training, model saving, dependency installation, or historical-file edits.
New manifests and outputs are written to a unique e0_3_* report directory.
This is an engineering test, NOT a head-discovery or mechanistic experiment.
No model weights or activations have been tested by merely creating this file.

API references: Transformers v5.6.0 modeling_qwen3.py; PEFT PeftModel docs;
PyTorch 2.11 Module forward_pre_hook docs. Actual compatibility is checked here.
https://huggingface.co/docs/peft/en/package_reference/peft_model
https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html
https://raw.githubusercontent.com/huggingface/transformers/v5.6.0/src/transformers/models/qwen3/modeling_qwen3.py
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import fields
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

ATOL = 1e-4
RTOL = 1e-5
torch = None  # Imported only during the GPU check, not --self-test.


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_target(positions, target):
    if any(type(p) is not int or p < 0 for p in positions) or len(set(positions)) != len(positions):
        raise ValueError("Positions must be unique nonnegative integers")
    return positions.index(target) if target in positions else None


def compare_runs(reference, candidate):
    result = {"samples": [], "pass": True, "atol": ATOL, "rtol": RTOL}
    if set(reference) != set(candidate):
        return {**result, "pass": False, "reason": "Sample IDs differ"}
    for tid, before in reference.items():
        after = candidate[tid]
        differences = {k: abs(before[k] - after[k]) for k in ("logp_true", "logp_false", "margin")}
        scores_ok = all(math.isfinite(before[k]) and math.isfinite(after[k]) and
                        math.isclose(before[k], after[k], rel_tol=RTOL, abs_tol=ATOL)
                        for k in differences)
        tokens_ok = before["generated_ids"] == after["generated_ids"]
        result["samples"].append({"trace_id": tid, "scores_close": scores_ok,
                                  "generated_ids_equal": tokens_ok, "absolute_differences": differences})
        result["pass"] = result["pass"] and scores_ok and tokens_ok
    return result


def select_samples(path):
    groups = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["trace_id"]
            parent, sep, label_name = tid.rpartition("_")
            if not sep or label_name not in ("valid", "invalid"):
                continue
            messages = row["messages"]
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError(f"Reference answer missing: {tid}")
            label = json.loads(messages[-1]["content"])
            if type(label.get("is_valid")) is not bool or label["is_valid"] != (label_name == "valid"):
                raise ValueError(f"Reference label/suffix mismatch: {tid}")
            group = groups.setdefault(parent, {})
            if label_name in group:
                raise ValueError(f"Duplicate legacy pair member: {tid}")
            group[label_name] = {"trace_id": tid, "protocol_id": row.get("protocol_id"),
                                 "messages": messages[:-1], "reference": label}
    selected = []
    for group in groups.values():
        if set(group) == {"valid", "invalid"}:
            if group["valid"]["protocol_id"] != group["invalid"]["protocol_id"]:
                raise ValueError("Pair crosses protocols")
            selected.extend([group["valid"], group["invalid"]])
            if len(selected) == 4:
                return selected
    raise ValueError("Could not find two complete valid/invalid test-ID pairs")


class HeadProbe:
    """Intercept the *input* of the whole o_proj wrapper (base + LoRA).

    The one target is the last native-prompt token. It is present both in
    candidate-score prefills and native-generation prefills. Later cached
    tokens must not be modified. Batch size 1, no padding are enforced.
    """
    def __init__(self, core, layer, head, mode):
        self.core, self.layer, self.head, self.mode = core, layer, head, mode
        if mode not in ("noop", "zero"):
            raise ValueError("Unknown hook mode")
        # PEFT BaseTuner.forward calls core.forward directly, bypassing hooks
        # on the outer CausalLM. Its Qwen3Model backbone is still invoked as
        # a module via core.model(...), so hook that inner module instead.
        self.position_module = core.model
        config = core.config
        self.n_heads = int(config.num_attention_heads)
        self.head_dim = int(getattr(config, "head_dim", None) or config.hidden_size // self.n_heads)
        if not 0 <= head < self.n_heads:
            raise ValueError("Query-head index out of range")
        self.module = core.model.layers[layer].self_attn.o_proj
        self.handles = []
        self.jobs = []
        self.current = None
        self.positions = None

    def start(self, name, target):
        if self.current is not None:
            raise RuntimeError("Previous probe job not ended")
        self.current = {"name": name, "target_absolute_position": target,
                        "core_calls": 0, "projection_calls": 0, "target_hits": 0,
                        "nonzero_target_hits": 0, "zero_verified_hits": 0,
                        "decode_calls": 0, "target_hits_during_decode": 0, "forward_examples": []}
        self.positions = None

    def end(self):
        result = self.current
        if result is None:
            raise RuntimeError("No active probe job")
        self.jobs.append(result)
        self.current = None
        self.positions = None
        return result

    def before_backbone(self, module, args, kwargs):
        if self.current is None:
            raise RuntimeError("Forward outside a declared hook job")
        if self.positions is not None:
            raise RuntimeError("Previous backbone positions were not consumed by projection hook")
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        embeds = kwargs.get("inputs_embeds")
        if ids is not None:
            batch, length = ids.shape
        elif embeds is not None:
            batch, length = embeds.shape[:2]
        else:
            raise RuntimeError("Cannot identify current input length")
        if batch != 1:
            raise RuntimeError("This check supports batch size one only")
        supplied = kwargs.get("position_ids")
        if supplied is None:
            supplied = kwargs.get("cache_position")
        if supplied is not None:
            positions = supplied.detach().cpu().reshape(-1).tolist()
            if len(positions) != length:
                raise RuntimeError("Position tensor does not match current query length")
        else:
            cache = kwargs.get("past_key_values")
            if cache is None:
                seen = 0
            elif hasattr(cache, "get_seq_length"):
                seen = int(cache.get_seq_length())
            else:
                raise RuntimeError("Unsupported cache API; refusing to guess token positions")
            positions = list(range(seen, seen + length))
        find_target(positions, self.current["target_absolute_position"])
        self.positions = positions
        self.current["core_calls"] += 1
        is_decode = len(positions) == 1 and positions[0] > self.current["target_absolute_position"]
        self.current["decode_calls"] += int(is_decode)
        if len(self.current["forward_examples"]) < 4:
            self.current["forward_examples"].append({"length": length, "first_position": positions[0],
                                                       "last_position": positions[-1], "is_decode": is_decode})

    def before_projection(self, module, args, kwargs):
        if self.current is None or self.positions is None:
            calls = self.current.get("core_calls", 0) if self.current else 0
            raise RuntimeError("Projection hook ran without backbone positions; "
                               f"backbone_calls={calls}, module={type(self.position_module).__name__}")
        positional = bool(args)
        key = None
        if positional:
            x = args[0]
        else:
            key = "x" if "x" in kwargs else "input"
            x = kwargs.get(key)
        if not torch.is_tensor(x) or x.ndim != 3 or x.shape[0] != 1:
            raise RuntimeError("Unexpected o_proj input shape")
        if x.shape[1] != len(self.positions) or x.shape[2] != self.n_heads * self.head_dim:
            raise RuntimeError("o_proj width/positions differ from query-head concatenation")
        self.current["projection_calls"] += 1
        at = find_target(self.positions, self.current["target_absolute_position"])
        # Consume positions once. The next decode step must get fresh positions.
        self.positions = None
        if at is None:
            return None
        self.current["target_hits"] += 1
        if self.current["core_calls"] > 1:
            self.current["target_hits_during_decode"] += 1
        lo, hi = self.head * self.head_dim, (self.head + 1) * self.head_dim
        old = x[:, at, lo:hi]
        if not torch.isfinite(old).all().item():
            raise RuntimeError("Nonfinite target activation")
        self.current["nonzero_target_hits"] += int(torch.count_nonzero(old).item() > 0)
        if self.mode == "noop":
            return None
        y = x.clone()
        y[:, at, lo:hi] = 0
        if torch.count_nonzero(y[:, at, lo:hi]).item() != 0:
            raise RuntimeError("Target slice was not zeroed")
        # Verify that restoring just the selected slice exactly recovers x.
        restored = y.clone()
        restored[:, at, lo:hi] = old
        if not torch.equal(restored, x):
            raise RuntimeError("Intervention changed values outside the target slice, or input was nonfinite")
        self.current["zero_verified_hits"] += 1
        if positional:
            return (y, *args[1:]), kwargs
        changed = dict(kwargs)
        changed[key] = y
        return args, changed

    def __enter__(self):
        try:
            self.handles.append(self.position_module.register_forward_pre_hook(self.before_backbone, with_kwargs=True))
            self.handles.append(self.module.register_forward_pre_hook(self.before_projection, with_kwargs=True))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False


@contextmanager
def job(probe, name, target):
    if probe:
        probe.start(name, target)
    try:
        yield
    finally:
        if probe and probe.current is not None:
            probe.end()


def prepare_samples(tokenizer, rows, budget):
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        native = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if tokenizer(prompt)["input_ids"] != native:
            raise ValueError("Native default tokenization differs from no-special-token encoding")
        prefix = prompt + '{"is_valid":'
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        candidates = {}
        for text in ("true,", "false,"):
            ids = tokenizer(prefix + text, add_special_tokens=False)["input_ids"]
            if ids[:len(prefix_ids)] != prefix_ids or len(ids) <= len(prefix_ids):
                raise ValueError("Candidate token boundary mismatch")
            if len(ids) > budget:
                raise ValueError("Diagnostic input exceeds budget; not truncating")
            candidates[text] = {"all_ids": ids, "suffix_ids": ids[len(prefix_ids):]}
        if not native or len(native) > budget:
            raise ValueError("Native input empty or exceeds budget")
        row.update({"prompt": prompt, "native_ids": native, "diagnostic_prefix_ids": prefix_ids,
                    "candidates": candidates, "hook_absolute_position": len(native) - 1})
    return rows


def evaluate_sample(model, tokenizer, row, device, max_new, probe=None):
    start = time.perf_counter()
    candidate_scores = {}
    for text in ("true,", "false,"):
        candidate = row["candidates"][text]
        ids = torch.tensor([candidate["all_ids"]], dtype=torch.long, device=device)
        with job(probe, row["trace_id"] + ":score:" + text, row["hook_absolute_position"]):
            with torch.inference_mode():
                output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                               use_cache=False, return_dict=True)
                p = len(row["diagnostic_prefix_ids"])
                n = len(candidate["suffix_ids"])
                # Each candidate token is predicted at the immediately preceding position.
                selected = output.logits[0, p-1:p+n-1, :].float()
                targets = torch.tensor(candidate["suffix_ids"], dtype=torch.long, device=selected.device)
                per_token = selected.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
                if per_token.numel() != n or not torch.isfinite(per_token).all().item():
                    raise RuntimeError("Candidate scores missing/nonfinite")
                candidate_scores[text] = {"token_ids": candidate["suffix_ids"],
                                          "token_logps": per_token.cpu().tolist(),
                                          "sum_logp": float(per_token.sum().item())}
                del output, selected, per_token
    native = torch.tensor([row["native_ids"]], dtype=torch.long, device=device)
    with job(probe, row["trace_id"] + ":generate", row["hook_absolute_position"]):
        with torch.inference_mode():
            generated = model.generate(input_ids=native, attention_mask=torch.ones_like(native),
                                       max_new_tokens=max_new, do_sample=False, use_cache=True,
                                       pad_token_id=tokenizer.eos_token_id,
                                       return_dict_in_generate=False)
    new_ids = generated[0, native.shape[1]:].detach().cpu().tolist()
    true = candidate_scores["true,"]["sum_logp"]
    false = candidate_scores["false,"]["sum_logp"]
    return {"trace_id": row["trace_id"], "logp_true": true, "logp_false": false,
            "margin": true - false, "candidate_details": candidate_scores,
            "generated_ids": new_ids, "raw_prediction": tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            "generated_token_count": len(new_ids), "hit_max_new_tokens": len(new_ids) >= max_new,
            "seconds": time.perf_counter() - start}


def historical_check(folder, current, args, adapter):
    pred_path = folder / "test_id_predictions.jsonl"
    run_path = folder / "run.json"
    result = {"directory": str(folder), "status": "UNAVAILABLE"}
    if not pred_path.is_file() or not run_path.is_file():
        return result
    old_run = read_json(run_path)
    result.update({"run_sha256": digest(run_path), "predictions_sha256": digest(pred_path), "run": old_run})
    wanted = {"model_path": str(args.model), "data_root": str(args.data), "supervision": "compact_delta",
              "max_length": args.max_length, "max_new_tokens": args.max_new_tokens, "do_sample": False,
              "adapter_path": str(adapter) if adapter else None}
    mismatch = {k: {"old": old_run.get(k), "current": v} for k, v in wanted.items() if old_run.get(k) != v}
    if mismatch:
        result.update({"status": "CONFIG_MISMATCH", "differences": mismatch})
        return result
    old = {}
    with pred_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get("trace_id") in current:
                    tid = item["trace_id"]
                    if tid in old:
                        raise ValueError("Duplicate selected trace_id in historical predictions")
                    old[tid] = item.get("raw_prediction")
    matches = {tid: isinstance(old.get(tid), str) and old[tid].strip() == row["raw_prediction"]
               for tid, row in current.items()}
    result.update({"status": "MATCH" if all(matches.values()) else "DIFFER",
                   "matching_samples": sum(matches.values()), "total": len(current), "matches": matches,
                   "old_selected_raw": old})
    return result


def adapter_status(model):
    states = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_A"):
            states.append({"module": name, "disabled": bool(module.disable_adapters),
                           "merged": list(module.merged_adapters), "active": list(module.active_adapters)})
    return {"count": len(states), "all_enabled": bool(states) and all(not s["disabled"] for s in states),
            "all_disabled": bool(states) and all(s["disabled"] for s in states),
            "all_unmerged": bool(states) and all(not s["merged"] for s in states), "layers": states}


def self_test():
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    check("prefill_target", find_target(list(range(10)), 9) == 9)
    check("cached_next_token_untouched", find_target([10], 9) is None)
    check("nonzero_absolute_offset", find_target([10, 11, 12], 11) == 1)
    try:
        find_target([1, 1], 1)
    except ValueError:
        check("duplicate_positions_rejected", True)
    else:
        raise AssertionError("duplicate positions accepted")
    base = {"x": {"logp_true": -1., "logp_false": -2., "margin": 1., "generated_ids": [1, 2]}}
    check("unchanged_scores_and_tokens", compare_runs(base, base)["pass"])
    different = {"x": {**base["x"], "generated_ids": [1, 3]}}
    check("token_change_detected", not compare_runs(base, different)["pass"])
    different = {"x": {**base["x"], "margin": float("nan")}}
    check("nonfinite_score_rejected", not compare_runs(base, different)["pass"])
    print(f"CPU helper checks: {len(checks)}/{len(checks)}. GPU, quantization and hooks remain untested.")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/protocol-state-tracking"))
    parser.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/models/Qwen3-8B"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int, choices=range(42, 47), default=44)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    args.data = args.data or args.root / "datasets/protocol_state_tracking_v1/chat/compact_delta"
    parent = args.root / "outputs/a5_mechanistic"
    if not args.root.is_dir():
        print("ERROR: project directory missing:", args.root)
        return
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="e0_3_v2_", dir=str(parent)))
    log = (out / "progress.log").open("a", encoding="utf-8", buffering=1)
    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
    report = {"stage": "E0.3", "revision": "v2_backbone_position_hook", "purpose": "Engineering verification only, not discovery or confirmation",
              "script_sha256": digest(__file__), "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "atol": ATOL, "rtol": RTOL, "conditions": {}, "comparisons": {}, "packages": {},
              "base_weight_hashes": {}, "adapter_states": {}, "scope_limits": [
                  "Four known test-ID examples only; not fresh confirmation data",
                  "Layer/head are fixed engineering choices, not ranked components",
                  "Only the final native-prompt token is intercepted; answer-phase and rule-span hooks need separate checks",
                  "Single GPU, batch one, no padding; other batch/cache regimes need separate checks",
                  "Historical replay on four inputs does not establish full-corpus equivalence"]}
    def save():
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    say("Report directory: " + str(out))
    started = time.perf_counter()
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        global torch
        import torch as torch_module
        torch = torch_module
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel, LoraConfig
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
            report["packages"][name] = metadata.version(name)
        report["gpu"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(0)
        adapter = args.root / "outputs" / f"qwen3_compact_seed{args.seed}"
        adapter_weight = adapter / "adapter_model.safetensors"
        report["adapter_path"] = str(adapter)
        report["adapter_config"] = read_json(adapter / "adapter_config.json")
        known_fields = {f.name for f in fields(LoraConfig)}
        unsupported = {k: v for k, v in report["adapter_config"].items() if k not in known_fields}
        def empty_or_disabled(v):
            return v is None or v is False or v == {} or v == []
        configured = {k: v for k, v in unsupported.items() if not empty_or_disabled(v)}
        report["adapter_extra_config"] = {
            "unsupported_fields": unsupported,
            "nonempty_unsupported_fields": configured,
            "status": "REVIEW_REQUIRED" if configured else "ONLY_EMPTY_OR_DISABLED" if unsupported else "NONE",
            "note": "Empty/disabled values recorded, not a blanket compatibility guarantee."
        }
        say("Adapter fields unrecognized by installed PEFT: " + json.dumps(unsupported, ensure_ascii=False))
        if configured:
            raise RuntimeError("Unsupported adapter configuration contains nonempty values; "
                               "inspect adapter_extra_config before treating this as the original model")
        report["adapter_weight_sha256_before"] = digest(adapter_weight)
        source = args.data / "test_id.jsonl"
        rows = select_samples(source)
        report["sample_source_sha256"] = digest(source)
        report["sample_ids"] = [x["trace_id"] for x in rows]
        report["model_config"] = read_json(args.model / "config.json")
        index = args.model / "model.safetensors.index.json"
        if index.is_file():
            names = sorted(set(read_json(index)["weight_map"].values()))
            report["weight_index_sha256"] = digest(index)
        else:
            names = [p.name for p in sorted(args.model.glob("model*.safetensors"))]
        if not names:
            raise FileNotFoundError("No base model safetensors found")
        for i, name in enumerate(names, 1):
            path = (args.model / name).resolve()
            if not path.is_relative_to(args.model.resolve()):
                raise ValueError("Weight index names a file outside model directory")
            say(f"Hashing base shard {i}/{len(names)}: {name}")
            report["base_weight_hashes"][name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
            save()
        report["tokenizer_files"] = {p.name: digest(p) for p in sorted(args.model.iterdir()) if p.is_file()
                                     and p.name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                                    "special_tokens_map.json", "config.json", "generation_config.json")}
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer EOS token is undefined")
        rows = prepare_samples(tokenizer, rows, args.max_length)
        (out / "samples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        report["quantization"] = quant.to_dict()
        say("Loading one 4-bit Qwen model on GPU 0; no adapter merge.")
        core = AutoModelForCausalLM.from_pretrained(str(args.model), local_files_only=True,
                                                   quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16)
        core.eval()
        core.config.use_cache = True
        report["attention_backend"] = getattr(core.config, "_attn_implementation", None)
        report["generation_config"] = core.generation_config.to_dict()
        report["runtime_device_map"] = {k: str(v) for k, v in getattr(core, "hf_device_map", {}).items()}
        if not 0 <= args.layer < len(core.model.layers):
            raise ValueError("Layer index out of range")
        device = core.get_input_embeddings().weight.device
        def condition(name, model, probe=None):
            result = {}
            say("Starting " + name)
            for i, row in enumerate(rows, 1):
                value = evaluate_sample(model, tokenizer, row, device, args.max_new_tokens, probe)
                result[row["trace_id"]] = value
                report["conditions"][name] = result
                save()
                say(f"  {name}: {i}/{len(rows)} tokens={value['generated_token_count']} seconds={value['seconds']:.1f}")
            return result
        base = condition("base_plain", core)
        say(f"Attaching seed{args.seed} adapter for inference.")
        model = PeftModel.from_pretrained(core, str(adapter), is_trainable=False)
        model.eval()
        core = model.get_base_model()
        state = adapter_status(model)
        report["adapter_states"]["initial"] = state
        if not state["all_enabled"] or not state["all_unmerged"]:
            raise RuntimeError("Adapter not fully enabled/unmerged")
        # Fail early on hook compatibility, before repeating the longer controls.
        first_id = rows[0]["trace_id"]
        preflight = HeadProbe(core, args.layer, args.head, "noop")
        report["hook_preflight_jobs"] = preflight.jobs
        report["hook_module_paths"] = {
            "position_context": "core.model",
            "position_context_class": type(preflight.position_module).__name__,
            "head_input": f"core.model.layers[{args.layer}].self_attn.o_proj",
            "head_input_class": type(preflight.module).__name__,
            "query_heads": preflight.n_heads,
            "head_dim": preflight.head_dim,
            "legacy_core_calls_counter": "Now counts the inner backbone calls."
        }
        say("Early hook preflight: one sample, candidate scoring and cached generation.")
        with preflight:
            preflight_result = evaluate_sample(model, tokenizer, rows[0], device, args.max_new_tokens, preflight)
        if len(preflight.jobs) != 3 or not all(
                j["core_calls"] == j["projection_calls"] and j["target_hits"] == 1
                and j["target_hits_during_decode"] == 0 for j in preflight.jobs):
            raise RuntimeError("Early hook preflight failed its call/position checks")
        if not preflight.jobs[-1]["decode_calls"]:
            raise RuntimeError("Early hook preflight did not exercise cached decode")
        report["hook_preflight_result"] = preflight_result
        report["hook_preflight_status"] = "CALLS_AND_POSITIONS_PASS"
        save()
        say("Early hook preflight: PASS")
        ft = condition("ft_clean", model)
        report["comparisons"]["early_noop_matches_clean"] = compare_runs(
            {first_id: ft[first_id]}, {first_id: preflight_result})
        repeat = condition("ft_repeat", model)
        report["comparisons"]["repeat"] = compare_runs(ft, repeat)
        with model.disable_adapter():
            state = adapter_status(model)
            report["adapter_states"]["disabled"] = state
            if not state["all_disabled"] or not state["all_unmerged"]:
                raise RuntimeError("Adapter disable context did not disable all LoRA layers")
            disabled = condition("adapter_disabled", model)
        report["comparisons"]["disabled_matches_plain_base"] = compare_runs(base, disabled)
        state = adapter_status(model)
        report["adapter_states"]["reenabled"] = state
        if not state["all_enabled"] or not state["all_unmerged"]:
            raise RuntimeError("Adapter did not re-enable after context exit")
        reenabled = condition("adapter_reenabled", model)
        report["comparisons"]["adapter_restore"] = compare_runs(ft, reenabled)
        noop = HeadProbe(core, args.layer, args.head, "noop")
        report["noop_hook_jobs"] = noop.jobs
        with noop:
            nooped = condition("noop_hook", model, noop)
        report["comparisons"]["noop_hook"] = compare_runs(ft, nooped)
        zero = HeadProbe(core, args.layer, args.head, "zero")
        report["zero_hook_jobs"] = zero.jobs
        with zero:
            condition("zero_head_slice", model, zero)
        restored = condition("after_hook_removed", model)
        report["comparisons"]["hook_restore"] = compare_runs(ft, restored)
        all_jobs = noop.jobs + zero.jobs
        report["hook_position_checks"] = {
            "expected_jobs": len(rows) * 3 * 2, "observed_jobs": len(all_jobs),
            "one_target_hit_per_job": all(j["target_hits"] == 1 for j in all_jobs),
            "projection_called_every_backbone_forward": all(j["core_calls"] == j["projection_calls"] for j in all_jobs),
            "no_target_reapplication_during_decode": all(j["target_hits_during_decode"] == 0 for j in all_jobs),
            "cached_decode_observed": all(j["decode_calls"] > 0 for j in all_jobs if j["name"].endswith(":generate")),
            "zero_applied_once_per_job": all(j["zero_verified_hits"] == 1 for j in zero.jobs),
            "nonzero_signal_actually_removed": all(j["nonzero_target_hits"] == 1 for j in zero.jobs),
            "hook_handles_removed": not noop.handles and not zero.handles,
        }
        hc = report["hook_position_checks"]
        hc["pass"] = hc["expected_jobs"] == hc["observed_jobs"] and all(
            v for k, v in hc.items() if k not in ("expected_jobs", "observed_jobs"))
        tag = "20261027_v1" if args.seed <= 44 else "20261028_v1"
        report["historical_base"] = historical_check(args.root / "outputs/qwen3_base_maxnew256_full_20261027", base, args, None)
        report["historical_adapter"] = historical_check(args.root / "outputs" / f"qwen3_compact_seed{args.seed}_maxnew256_full_{tag}", ft, args, adapter)
        report["adapter_weight_sha256_after"] = digest(adapter_weight)
        report["adapter_file_unchanged"] = report["adapter_weight_sha256_before"] == report["adapter_weight_sha256_after"]
        report["all_candidate_scores_finite"] = all(math.isfinite(x[k]) for run in report["conditions"].values()
                                                     for x in run.values() for k in ("logp_true", "logp_false", "margin"))
        report["clean_generation_budget_ok"] = all(not x["hit_max_new_tokens"] for name, run in report["conditions"].items()
                                                    if name != "zero_head_slice" for x in run.values())
        technical = (all(v["pass"] for v in report["comparisons"].values()) and hc["pass"]
                     and report["adapter_file_unchanged"] and report["all_candidate_scores_finite"]
                     and report["clean_generation_budget_ok"])
        report["technical_status"] = "PASS" if technical else "NEEDS_REVIEW"
        history_ok = report["historical_base"]["status"] == "MATCH" and report["historical_adapter"]["status"] == "MATCH"
        report["overall_status"] = "PASS_FOR_THIS_ENGINEERING_SCOPE" if technical and history_ok else "NEEDS_REVIEW"
        report["peak_allocated_gib"] = torch.cuda.max_memory_allocated(0) / 1024**3
        report["peak_reserved_gib"] = torch.cuda.max_memory_reserved(0) / 1024**3
    except Exception as exc:
        report["overall_status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        say("ERROR: " + report["error"])
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        save()
        summary = ["=== E0.3 v2 SUMMARY ===", "overall: " + report.get("overall_status", "INCOMPLETE"),
                   "technical: " + report.get("technical_status", "INCOMPLETE"),
                   "base_shards_hashed: " + str(len(report["base_weight_hashes"]))]
        summary.append("position_hook: core.model (inner backbone)")
        summary.append("early_hook_preflight: " + report.get("hook_preflight_status", "NOT_COMPLETED"))
        summary.append("adapter_extra_config: " + report.get("adapter_extra_config", {}).get("status", "NOT_CHECKED"))
        for name, comparison in report["comparisons"].items():
            summary.append(name + ": " + ("PASS" if comparison["pass"] else "NEEDS_REVIEW"))
        if "hook_position_checks" in report:
            summary.append("hook_positions_and_cache: " + ("PASS" if report["hook_position_checks"]["pass"] else "NEEDS_REVIEW"))
        for key in ("historical_base", "historical_adapter"):
            if key in report:
                value = report[key]
                summary.append(f"{key}: {value['status']} {value.get('matching_samples', 0)}/{value.get('total', len(report.get('sample_ids', [])))}")
        for key in ("adapter_file_unchanged", "all_candidate_scores_finite", "clean_generation_budget_ok", "peak_allocated_gib", "elapsed_seconds"):
            if key in report:
                value = report[key]
                summary.append(f"{key}: {value:.3f}" if type(value) is float else f"{key}: {value}")
        if "error" in report:
            summary.append("error: " + report["error"])
        summary.extend(["Scope: 4 known ID samples, fixed engineering head/position; no mechanistic claim.", "Saved: " + str(out / "report.json")])
        text = "\n".join(summary)
        (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
        say(text)
        log.close()


if __name__ == "__main__":
    main()

