"""Export the tested BF16 merge and probe vLLM 0.17.1 with saved token inputs."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from benchmark_inference import gpu_snapshot
from common import read_jsonl, save_json, score_response
from run import inference_model, tokenizer_for


SERVED_MODEL = "copilot-state-qa"


def server_command(model, port, max_length=8192, memory_utilization=.90):
    return [sys.executable, "-u", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model), "--served-model-name", SERVED_MODEL,
            "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
            "--tensor-parallel-size", "1", "--max-num-seqs", "1",
            "--max-model-len", str(max_length), "--gpu-memory-utilization", str(memory_utilization),
            "--generation-config", "vllm", "--no-enable-prefix-caching"]


def completion_payload(case, generation_config, max_tokens):
    eos = generation_config.get("eos_token_id")
    eos = [eos] if isinstance(eos, int) else eos or []
    return {"model": SERVED_MODEL, "prompt": case["input_ids"], "add_special_tokens": False,
            "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "top_k": -1,
            "min_p": 0.0, "seed": 42, "n": 1, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True,
            "stop_token_ids": eos, "ignore_eos": False,
            "repetition_penalty": generation_config.get("repetition_penalty", 1.0),
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "skip_special_tokens": True}


def stream_completion(opener, base_url, payload, timeout):
    request = Request(base_url + "/v1/completions", data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    token_ids, fragments = [], []
    first_at = None
    first_chunk_tokens = 0
    finish = None
    usage = None
    prompt_verified = False
    done = False
    begin = time.perf_counter()
    try:
        with opener.open(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                if chunk.get("usage") is not None:
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    if choice.get("prompt_token_ids") is not None:
                        if choice["prompt_token_ids"] != payload["prompt"]:
                            raise ValueError("Server prompt IDs differ from the saved Transformers inputs")
                        prompt_verified = True
                    ids = choice.get("token_ids") or []
                    if ids:
                        if first_at is None:
                            first_at = time.perf_counter()
                            first_chunk_tokens = len(ids)
                        token_ids.extend(ids)
                    fragments.append(choice.get("text") or "")
                    if choice.get("finish_reason") is not None:
                        finish = choice["finish_reason"]
    except HTTPError as exc:
        raise RuntimeError(f"vLLM HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc
    end = time.perf_counter()
    if not done or finish not in {"stop", "length"} or first_at is None or not prompt_verified:
        raise RuntimeError("Incomplete stream, missing token IDs, or unverified prompt; timing is not valid")
    if usage is not None and (usage["prompt_tokens"] != len(payload["prompt"]) or
                              usage["completion_tokens"] != len(token_ids)):
        raise ValueError("Stream token counts disagree with server usage")
    decode = end - first_at
    decode_tokens = len(token_ids) - first_chunk_tokens
    return {"generated_token_ids": token_ids, "streamed_text": "".join(fragments),
            "input_tokens": len(payload["prompt"]), "generated_tokens": len(token_ids),
            "latency_s": end - begin, "first_token_latency_s": first_at - begin,
            "first_chunk_tokens": first_chunk_tokens, "decode_tokens": decode_tokens,
            "decode_s": decode,
            "decode_tokens_per_second": decode_tokens / decode if decode_tokens and decode > 0 else None,
            "finish_reason": finish, "prompt_token_ids_verified": prompt_verified, "usage": usage}


def export_model(args):
    selection = json.loads(args.selection.read_text("utf-8"))
    config = selection["config"]
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Export to a new/empty directory; existing weights are not overwritten")
    model = inference_model(config["model"], config["revision"], "none", config["adapter"], "bf16", True)
    tokenizer = tokenizer_for(config["model"], config["revision"])
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(args.output))
    save_json(args.output / "deployment.json", {
        "source_config": config, "deployment": "bf16_merged", "dtype": "bfloat16",
        "generation_config": model.generation_config.to_dict(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")}})
    print(f"Merged model exported: {args.output.resolve()}")
    return 0


def wait_ready(process, opener, base_url, timeout, log_path):
    begin = time.monotonic()
    next_message = begin + 30
    while time.monotonic() - begin < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {process.returncode}; see {log_path}")
        try:
            with opener.open(base_url + "/health", timeout=2) as response:
                if response.status == 200:
                    return time.monotonic() - begin
        except (OSError, URLError):
            pass
        if time.monotonic() >= next_message:
            print(f"Waiting for vLLM startup/compilation ({time.monotonic() - begin:.0f}s); log: {log_path}", flush=True)
            next_message += 30
        time.sleep(.5)
    raise TimeoutError(f"vLLM was not ready within {timeout}s; see {log_path}")


def stop_server(process):
    if os.name == "nt":
        if process.poll() is None:
            process.terminate()
    else:
        # Popen created this isolated process group; terminate its engine workers as well.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()


def benchmark(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use python, not torchrun")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("gpu-memory-utilization must be between zero and one")
    selection = json.loads(args.selection.read_text("utf-8"))
    config, cases = selection["config"], selection["cases"]
    deployment = json.loads((args.model / "deployment.json").read_text("utf-8"))
    if deployment["deployment"] != "bf16_merged" or any(
            deployment["source_config"][k] != config[k] for k in ("model", "revision", "adapter")):
        raise ValueError("Exported weights must use the same base/revision/adapter as the saved probe")
    reference_dir = args.selection.parent / "bf16_merged"
    reference = read_jsonl(reference_dir / "predictions.jsonl")
    baseline = json.loads((reference_dir / "summary.json").read_text("utf-8"))
    if baseline["status"] != "complete" or [p["id"] for p in reference] != [c["id"] for c in cases] or any(
            p["expected"] != c["expected"] or p["input_tokens"] != len(c["input_ids"])
            for p, c in zip(reference, cases)):
        raise ValueError("Transformers BF16 baseline does not match the saved cases/labels/input lengths")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory; previous measurements are not overwritten")
    version = importlib.metadata.version("vllm")
    tokenizer = tokenizer_for(str(args.model), None)
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = server_command(args.model.resolve(), port, config["max_length"], args.gpu_memory_utilization)
    base_url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    environment = dict(os.environ)
    environment.pop("VLLM_API_KEY", None)
    log_path = args.output / "server.log"
    run = {"config": config, "vllm_version": version, "command": command,
           "prefix_caching": False, "source_selection": str(args.selection.resolve()),
           "merged_model": str(args.model.resolve()), "gpu_snapshot_before": gpu_snapshot(),
           "timing": "Local HTTP streaming wall time, including IPC/HTTP/detokenization; "
                     "HF baseline uses generation wall time and CUDA-event TTFT/decode. "
                     "Loading, compilation, warmups, and client token decoding/scoring excluded."}
    save_json(args.output / "run.json", run)
    print(f"Starting vLLM {version}; first-start compilation may take several minutes. Log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=os.name != "nt")
        try:
            run["startup_s"] = wait_ready(process, opener, base_url, args.startup_timeout, log_path)
            for index, case in enumerate(cases):
                print(f"Warmup {index + 1}/{len(cases)} (excluded)", flush=True)
                stream_completion(opener, base_url, completion_payload(case, deployment["generation_config"], 8),
                                  args.request_timeout)
            run["gpu_snapshot_after_warmup"] = gpu_snapshot()
            save_json(args.output / "run.json", run)
            predictions = []
            with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
                for case, old in zip(cases, reference):
                    result = stream_completion(opener, base_url, completion_payload(
                        case, deployment["generation_config"], config["max_new_tokens"]), args.request_timeout)
                    text = tokenizer.decode(result["generated_token_ids"], skip_special_tokens=True).strip()
                    result.update(id=case["id"], session_id=case["session_id"], task=case["task"],
                                  question=case["question"], expected=case["expected"], raw_response=text,
                                  score=score_response(text, case["expected"], case["task"],
                                                       result["finish_reason"] == "length"),
                                  identical_to_transformers_bf16_merged=text == old["raw_response"])
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    predictions.append(result)
                    rate = result["decode_tokens_per_second"]
                    rate_text = f"{rate:.2f}" if rate is not None else "N/A"
                    print(f"{len(predictions)}/{len(cases)} {case['task']}: total={result['latency_s']:.3f}s "
                          f"TTFT={result['first_token_latency_s']:.3f}s decode={rate_text} tok/s "
                          f"facts={result['score']['facts_correct']}", flush=True)
            decode_time = sum(p["decode_s"] for p in predictions)
            summary = {"status": "complete", "mode": "vllm_bf16_merged", "n": len(predictions),
                       "ids": [p["id"] for p in predictions],
                       "latency_median_s": statistics.median(p["latency_s"] for p in predictions),
                       "ttft_median_s": statistics.median(p["first_token_latency_s"] for p in predictions),
                       "decode_tokens_per_second": sum(p["decode_tokens"] for p in predictions) / decode_time,
                       "output_tokens": sum(p["generated_tokens"] for p in predictions),
                       "facts_correct": sum(p["score"]["facts_correct"] for p in predictions),
                       "identical_outputs_vs_transformers_bf16_merged": sum(
                           p["identical_to_transformers_bf16_merged"] for p in predictions),
                       "gpu_snapshot_after": gpu_snapshot()}
            save_json(args.output / "summary.json", summary)
            save_json(args.output / "comparison.json", {
                "config": config, "n": len(cases), "modes": [baseline, summary],
                "median_latency_speedup": baseline["latency_median_s"] / summary["latency_median_s"],
                "decode_rate_ratio": summary["decode_tokens_per_second"] / baseline["decode_tokens_per_second"],
                "interpretation": "Same saved inputs and scoring; HTTP-observed versus HF/CUDA timings. "
                                  "Output lengths may differ. This is a small deployment probe, not accuracy validation."})
            for s in (baseline, summary):
                print(f"{s['mode']:<24} total={s['latency_median_s']:.3f}s TTFT={s['ttft_median_s']:.3f}s "
                      f"decode={s['decode_tokens_per_second']:.2f} tok/s facts={s['facts_correct']}/{s['n']}")
            print(f"Report: {args.output.resolve() / 'comparison.json'}")
        except BaseException as exc:
            save_json(args.output / "failure.json", {"error": str(exc), "server_log": str(log_path.resolve())})
            raise
        finally:
            stop_server(process)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--selection", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--selection", type=Path, required=True)
    bench.add_argument("--model", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--gpu-memory-utilization", type=float, default=.90)
    bench.add_argument("--startup-timeout", type=float, default=600)
    bench.add_argument("--request-timeout", type=float, default=180)
    serve = commands.add_parser("serve")
    serve.add_argument("--model", type=Path, required=True)
    serve.add_argument("--port", type=int, default=8008)
    serve.add_argument("--max-model-len", type=int, default=8192)
    serve.add_argument("--gpu-memory-utilization", type=float, default=.90)
    args = parser.parse_args()
    if args.command == "export":
        return export_model(args)
    if args.command == "benchmark":
        return benchmark(args)
    if not (args.model / "deployment.json").exists():
        parser.error("Run export first to create the merged model")
    print(f"OpenAI-compatible API: http://127.0.0.1:{args.port}/v1", flush=True)
    command = server_command(args.model.resolve(), args.port, args.max_model_len, args.gpu_memory_utilization)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    raise SystemExit(main())
