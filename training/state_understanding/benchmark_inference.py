"""Small, paired deployment probe using the frozen QA prompts and scorer."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

from common import (CONTRACT_VERSION, PROMPT_VERSION, dataset_metadata, evaluation_pairs,
                    load_data, prompt_ids, read_jsonl, save_json, score_response)
from run import inference_model, tokenizer_for


MODES = {
    "nf4_default": {"quantization": "nf4", "adapter_dtype": "default", "merge_adapter": False},
    "nf4_bf16_adapter": {"quantization": "nf4", "adapter_dtype": "bf16", "merge_adapter": False},
    "bf16_adapter": {"quantization": "none", "adapter_dtype": "bf16", "merge_adapter": False},
    "bf16_merged": {"quantization": "none", "adapter_dtype": "bf16", "merge_adapter": True},
}
DEFAULT_TASKS = ["current", "partner_response", "partner_forecast"]


def select_cases(pairs, tokenizer, tasks, per_task=1, forecast_horizon=5.0):
    """Select by prompt length only, never by model outputs or reference values."""
    cases = []
    for task in tasks:
        candidates = []
        for row, meta in pairs:
            if meta["task"] != task:
                continue
            if task == "partner_forecast" and meta["horizon_s"] != forecast_horizon:
                continue
            ids = prompt_ids(tokenizer, row, task)
            candidates.append({"id": meta["id"], "session_id": meta["session_id"], "task": task,
                               "question": json.loads(row["prompt"][-1]["content"])["question"],
                               "input_ids": ids, "expected": meta["expected"]})
        if len(candidates) < per_task:
            raise ValueError(f"Need {per_task} candidates for {task}, found {len(candidates)}")
        candidates.sort(key=lambda c: (len(c["input_ids"]), c["id"]))
        cases.extend(candidates[(i + 1) * len(candidates) // (per_task + 1)] for i in range(per_task))
    return cases


def gpu_snapshot():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        return {"columns": ["uuid", "name", "utilization_percent", "memory_used_MiB", "memory_total_MiB"],
                "csv": result.stdout.strip(), "error": result.stderr.strip() if result.returncode else None}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def model_details(model):
    import torch
    storage, adapters = Counter(), Counter()
    for name, parameter in model.named_parameters():
        storage[str(parameter.dtype)] += parameter.numel()
        if ".lora_A." in name or ".lora_B." in name:
            adapters[str(parameter.dtype)] += parameter.numel()
    return {"class": type(model).__name__, "device_map": {str(k): str(v) for k, v in
            getattr(model, "hf_device_map", {}).items()}, "parameter_elements_by_storage_dtype": dict(storage),
            "adapter_elements_by_dtype": dict(adapters), "model_use_cache": model.config.use_cache,
            "generation_use_cache": model.generation_config.use_cache,
            "attention_implementation": getattr(model.config, "_attn_implementation", None),
            "gpu": torch.cuda.get_device_name(), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device_index": torch.cuda.current_device(), "cuda_runtime": torch.version.cuda,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "transformers", "peft", "accelerate", "bitsandbytes")}}


def warm_up(model, ids, pad_token_id):
    import torch
    device = next(model.parameters()).device
    inputs = torch.tensor([ids], device=device)
    trace = []
    target = model.get_base_model() if hasattr(model, "get_base_model") else model

    def observe_cache(module, args, kwargs, output):
        cache = getattr(output, "past_key_values", None)
        trace.append({"use_cache_argument": kwargs.get("use_cache"),
                      "returned_cache_type": type(cache).__name__ if cache is not None else None})

    hook = target.register_forward_hook(observe_cache, with_kwargs=True)
    try:
        with torch.inference_mode():
            model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                           max_new_tokens=8, do_sample=False, pad_token_id=pad_token_id)
        torch.cuda.synchronize()
    finally:
        hook.remove()
    return trace


def measure_generation(model, tokenizer, case, max_new_tokens):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    device = next(model.parameters()).device
    inputs = torch.tensor([case["input_ids"]], device=device)
    start_event, first_event, end_event = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    class FirstTokenTimer(StoppingCriteria):
        def __init__(self):
            self.recorded = False
            self.not_done = torch.zeros(1, device=device, dtype=torch.bool)

        def __call__(self, input_ids, scores, **kwargs):
            if not self.recorded:
                first_event.record()
                self.recorded = True
            return self.not_done

    timer = FirstTokenTimer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    start_event.record()
    with torch.inference_mode():
        generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                   max_new_tokens=max_new_tokens, do_sample=False,
                                   pad_token_id=tokenizer.pad_token_id,
                                   stopping_criteria=StoppingCriteriaList([timer]))
    end_event.record()
    torch.cuda.synchronize()
    latency = time.perf_counter() - begin
    if not timer.recorded:
        raise RuntimeError("First-token callback was not invoked; cannot report valid TTFT")
    ttft, decode = start_event.elapsed_time(first_event) / 1000, first_event.elapsed_time(end_event) / 1000
    tokens = generated[0, inputs.shape[1]:].tolist()
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos or []
    truncated = len(tokens) >= max_new_tokens and bool(tokens) and tokens[-1] not in eos
    return {"id": case["id"], "session_id": case["session_id"], "task": case["task"],
            "question": case["question"], "expected": case["expected"], "raw_response": text,
            "input_tokens": inputs.shape[1], "generated_tokens": len(tokens), "latency_s": latency,
            "first_token_latency_s": ttft, "decode_s": decode,
            "decode_tokens_per_second": (len(tokens) - 1) / decode if len(tokens) > 1 and decode > 0 else None,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 1024 ** 3,
            "score": score_response(text, case["expected"], case["task"], truncated)}


def worker(args):
    import torch
    from transformers import set_seed

    selection = json.loads(args.worker.read_text("utf-8"))
    config, cases = selection["config"], selection["cases"]
    output = args.worker.parent / args.mode
    output.mkdir()
    stage = "load_model"
    snapshot = gpu_snapshot()
    try:
        set_seed(42)
        begin = time.perf_counter()
        model = inference_model(config["model"], config["revision"], adapter=config["adapter"], **MODES[args.mode])
        load_seconds = time.perf_counter() - begin
        tokenizer = tokenizer_for(config["model"], config["revision"])
        details = model_details(model)
        stage = "warmup"
        details["warmup_cache_trace"] = warm_up(model, cases[0]["input_ids"], tokenizer.pad_token_id)
        details["resident_allocated_GiB"] = torch.cuda.memory_allocated() / 1024 ** 3
        free, total = torch.cuda.mem_get_info()
        details["device_free_GiB_after_warmup"] = free / 1024 ** 3
        details["device_total_GiB"] = total / 1024 ** 3
        save_json(output / "run.json", {**config, **MODES[args.mode], "mode": args.mode,
                  "model_load_and_merge_s": load_seconds, "model_details": details,
                  "gpu_snapshot_before_load": snapshot,
                  "timing": "Wall generation latency; CUDA-event TTFT/decode; excludes loading/tokenization/warmup"})
        stage = "generate"
        predictions = []
        with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for index, case in enumerate(cases):
                result = measure_generation(model, tokenizer, case, config["max_new_tokens"])
                handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                predictions.append(result)
                rate = result["decode_tokens_per_second"]
                print(f"  {args.mode} {index + 1}/{len(cases)} {case['task']}: "
                      f"total={result['latency_s']:.3f}s TTFT={result['first_token_latency_s']:.3f}s "
                      f"decode={rate:.2f} tok/s" if rate is not None else
                      f"  {args.mode} {index + 1}/{len(cases)}: one output token", flush=True)
        stage = "write_summary"
        summary = {"status": "complete", "mode": args.mode, "n": len(predictions),
                   "ids": [p["id"] for p in predictions],
                   "latency_median_s": statistics.median(p["latency_s"] for p in predictions),
                   "ttft_median_s": statistics.median(p["first_token_latency_s"] for p in predictions),
                   "decode_tokens_per_second": (sum(p["generated_tokens"] - 1 for p in predictions) /
                                                sum(p["decode_s"] for p in predictions)),
                   "peak_reserved_GiB": max(p["peak_reserved_GiB"] for p in predictions),
                   "facts_correct": sum(p["score"]["facts_correct"] for p in predictions),
                   "output_tokens": sum(p["generated_tokens"] for p in predictions),
                   "gpu_snapshot_after": gpu_snapshot()}
        save_json(output / "summary.json", summary)
        return 0
    except Exception as exc:
        save_json(output / "summary.json", {"status": "oom" if isinstance(exc, torch.cuda.OutOfMemoryError)
                  else "failed", "mode": args.mode, "stage": stage, "error": str(exc),
                  "gpu_snapshot_before_load": snapshot})
        traceback.print_exc()
        return 1


def benchmark(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use python, not torchrun: each mode is a fresh single-GPU process")
    if args.per_task < 1 or args.max_new_tokens < 1:
        raise ValueError("per-task and max-new-tokens must be positive")
    if len(set(args.modes)) != len(args.modes) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Do not repeat modes or tasks")
    output = args.output or Path("results") / ("inference_deployment_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; previous measurements are not overwritten")
    rows, meta = load_data(args.data)
    tokenizer = tokenizer_for(args.model, args.revision)
    cases = select_cases(evaluation_pairs(rows, meta, "validation", args.tasks), tokenizer,
                         args.tasks, args.per_task, args.forecast_horizon)
    for case in cases:
        if len(case["input_ids"]) + args.max_new_tokens > args.max_length:
            raise ValueError(f"{case['id']}: prompt plus generation budget exceeds max-length; do not truncate")
    config = {"model": args.model, "revision": args.revision, "adapter": args.adapter,
              "max_new_tokens": args.max_new_tokens, "max_length": args.max_length,
              "split": "validation", "do_sample": False, "enable_thinking": False, "seed": 42,
              "contract_version": CONTRACT_VERSION, "prompt_version": PROMPT_VERSION,
              **dataset_metadata(args.data)}
    output.mkdir(parents=True, exist_ok=True)
    selection = output.resolve() / "selection.json"
    save_json(selection, {"config": config, "cases": cases,
              "selection": "Fixed prompt-length quantiles per task; no label/output-based selection"})
    summaries = []
    for mode in args.modes:
        print(f"\nStarting {mode}: {len(cases)} fixed cases (fresh process)", flush=True)
        process = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                                  "--worker", str(selection), "--mode", mode])
        path = output / mode / "summary.json"
        summary = json.loads(path.read_text("utf-8")) if path.exists() else {
            "mode": mode, "status": "failed", "error": f"Worker exited with code {process.returncode}"}
        summaries.append(summary)
    baseline_path = output / "nf4_default" / "predictions.jsonl"
    baseline = {p["id"]: p for p in read_jsonl(baseline_path)} if baseline_path.exists() else {}
    for summary in summaries:
        if summary["status"] == "complete" and baseline:
            predictions = read_jsonl(output / summary["mode"] / "predictions.jsonl")
            shared = [p for p in predictions if p["id"] in baseline]
            summary["paired_outputs_vs_nf4_default"] = len(shared)
            summary["identical_outputs_vs_nf4_default"] = sum(
                p["raw_response"] == baseline[p["id"]]["raw_response"] for p in shared)
    save_json(output / "comparison.json", {"config": config, "n": len(cases), "modes": summaries,
              "interpretation": "Small deployment probe, not a validation accuracy estimate. "
              "Total latency also depends on output length; inspect per-case timings and dtype/cache traces."})
    print("\nMode                       Status    Total(s) TTFT(s) Decode(tok/s) PeakReserved(GiB) Facts", flush=True)
    for s in summaries:
        if s["status"] == "complete":
            print(f"{s['mode']:<26} complete {s['latency_median_s']:>8.3f} {s['ttft_median_s']:>7.3f} "
                  f"{s['decode_tokens_per_second']:>13.2f} {s['peak_reserved_GiB']:>17.2f} {s['facts_correct']}/{s['n']}")
        else:
            print(f"{s['mode']:<26} {s['status']}: {s['error']}")
    print(f"Report: {output.resolve() / 'comparison.json'}")
    return int(any(s["status"] != "complete" for s in summaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--model")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--adapter")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--per-task", type=int, default=1)
    parser.add_argument("--forecast-horizon", type=float, default=5.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=list(MODES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.mode:
            parser.error("Worker requires --mode")
        return worker(args)
    if not args.model or not args.adapter:
        parser.error("--model and --adapter are required")
    return benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
