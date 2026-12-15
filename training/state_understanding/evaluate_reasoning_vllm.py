"""BF16/vLLM baseline evaluation for the reconstructed reasoning dataset."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
from urllib.request import ProxyHandler, build_opener

from common import (CONTRACTS, dataset_metadata, evaluation_pairs, load_data, prompt_ids,
                    read_jsonl, save_json, score_response, summarize_predictions)
from deploy_vllm import completion_payload, server_command, stop_server, stream_completion, wait_ready
from reasoning_protocol import SCHEMAS, VERSION, response_schema
from run import tokenizer_for


def report(predictions, planned):
    result = summarize_predictions(predictions)
    result["complete"] = len(predictions) == planned
    result["planned"] = planned
    result["evaluation_scopes"] = {}
    for scope, items in (("retained_legacy_facts", [p for p in predictions if p["task"] not in SCHEMAS]),
                         ("new_weak_label_semantics", [p for p in predictions if p["task"] in SCHEMAS])):
        if items:
            result["evaluation_scopes"][scope] = summarize_predictions(items)["overall"]
    result["deployment"] = "BF16, vLLM, greedy, thinking disabled; same global schema constraints for all models"
    return result


def evaluate(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use python, not torchrun")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory; prior predictions are preserved")
    rows, meta = load_data(args.data)
    pairs = evaluation_pairs(rows, meta, args.split, args.tasks)
    if args.limit:
        pairs = pairs[:args.limit]
    tokenizer = tokenizer_for(str(args.model), None)
    jobs = [(row, item, prompt_ids(tokenizer, row, item["task"])) for row, item in pairs]
    maximum = max(len(ids) for _, _, ids in jobs)
    if maximum + args.max_new_tokens > args.max_model_len:
        raise ValueError(f"Longest prompt {maximum} + budget {args.max_new_tokens} > {args.max_model_len}; raise the limit, do not truncate")
    generation_path = args.model / "generation_config.json"
    generation = json.loads(generation_path.read_text("utf-8")) if generation_path.exists() else {"eos_token_id": tokenizer.eos_token_id}
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = server_command(args.model.resolve(), port, args.max_model_len, args.gpu_memory_utilization)
    run = {"model": str(args.model.resolve()), "split": args.split, "tasks": args.tasks, "n": len(jobs),
           "reasoning_version": VERSION, **dataset_metadata(args.data), "max_length": args.max_model_len,
           "max_new_tokens": args.max_new_tokens, "enable_thinking": False, "do_sample": False,
           "seed": 42, "global_schema_constraints": True, "vllm_version": importlib.metadata.version("vllm"),
           "max_prompt_tokens": maximum, "command": command, "prefix_caching": False,
           "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "interpretation": "Weak-label behavior/goal consistency; not verified human intention or causal flight-control success"}
    save_json(args.output / "run.json", run)
    opener = build_opener(ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"
    environment = dict(os.environ)
    environment.pop("VLLM_API_KEY", None)
    log_path = args.output / "server.log"
    print(f"Starting BF16 vLLM for {len(jobs)} {args.split} examples; log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=os.name != "nt")
        try:
            run["startup_s"] = wait_ready(process, opener, base_url, args.startup_timeout, log_path)
            stream_completion(opener, base_url, completion_payload({"input_ids": jobs[0][2]}, generation, 8), args.request_timeout)
            save_json(args.output / "run.json", run)
            predictions = []
            try:
                with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
                    for row, item, ids in jobs:
                        payload = completion_payload({"input_ids": ids}, generation, args.max_new_tokens)
                        if item["task"] in SCHEMAS:
                            payload["structured_outputs"] = {"json": response_schema(item["task"])}
                        result = stream_completion(opener, base_url, payload, args.request_timeout)
                        raw = tokenizer.decode(result["generated_token_ids"], skip_special_tokens=True).strip()
                        result.update(id=item["id"], session_id=item["session_id"], task=item["task"],
                                      source_example_id=item.get("source_example_id"),
                                      scenario_variant=item.get("scenario_variant"),
                                      expected=item["expected"], raw_response=raw,
                                      question=json.loads(row["prompt"][-1]["content"])["question"],
                                      score=score_response(raw, item["expected"], item["task"], result["finish_reason"] == "length"))
                        handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                        handle.flush()
                        predictions.append(result)
                        print(f"{len(predictions)}/{len(jobs)} {item['task']} facts={result['score']['facts_correct']} {result['latency_s']:.2f}s", flush=True)
            finally:
                if predictions:
                    save_json(args.output / "metrics.json", report(predictions, len(jobs)))
            with (args.output / "errors.jsonl").open("w", encoding="utf-8") as handle:
                for item in predictions:
                    if not item["score"]["correct"]:
                        handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"Complete: {args.output / 'metrics.json'}", flush=True)
        finally:
            stop_server(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Original BF16 Qwen3-8B or an exported BF16 merged directory")
    parser.add_argument("--data", default="data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--tasks", choices=sorted(CONTRACTS), nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.90)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=180)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
