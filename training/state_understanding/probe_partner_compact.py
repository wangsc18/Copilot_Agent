"""Prepare three past-only windows and compare full, compact, and joint brief outputs."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
from urllib.request import ProxyHandler, build_opener

from common import dataset_metadata, load_data, save_json, score_response
import compact_partner_protocol as compact
from deploy_vllm import completion_payload, server_command, stop_server, stream_completion, wait_ready
from partner_protocol import messages as full_messages
from run import tokenizer_for


TASKS = ("partner_action", "partner_response")
MODES = ("full", "compact", "brief")


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new probe output directory")
    rows, meta = load_data(args.data)
    paired = {}
    for row, item in zip(rows["validation"], meta["validation"]):
        if item["task"] in TASKS:
            key = tuple(item[k] for k in ("session_id", "clip_id", "source_seq", "as_of_s"))
            paired.setdefault(key, {})[item["task"]] = (row, item)
    groups = {name: [] for name in ("no_axis_change", "one_axis_change", "multi_axis_change")}
    for key, pair in paired.items():
        if set(pair) != set(TASKS):
            continue
        contexts = {t: json.loads(pair[t][0]["prompt"][-1]["content"]) for t in TASKS}
        a, r = [dict(contexts[t]) for t in TASKS]
        a.pop("question", None)
        r.pop("question", None)
        if a != r:
            raise ValueError("Paired observations must contain the same causal evidence")
        evidence = a["control_evidence"]
        changed = sum(spec["kind"] != "command_phase" and evidence["coverage_complete"]
                      and evidence["signals"][name]["quality"] == "valid"
                      and evidence["signals"][name].get("first_change_at_s") is not None
                      for name, spec in evidence["fields"].items())
        group = "no_axis_change" if changed == 0 else "one_axis_change" if changed == 1 else "multi_axis_change"
        expected = {t: pair[t][1]["expected"] for t in TASKS}
        if expected[TASKS[0]]["status"] != expected[TASKS[1]]["status"]:
            raise ValueError("Joint brief requires the same observation status")
        case = {"id": pair[TASKS[0]][1]["id"], "session_id": key[0], "as_of_s": key[3],
                "group": group, "context": contexts[TASKS[0]], "expected": expected,
                "full_messages": {t: full_messages(pair[t][0], t) for t in TASKS},
                "compact_messages": {t: compact.messages(contexts[t], t) for t in TASKS},
                "brief_messages": compact.messages(contexts[TASKS[0]], "partner_brief"),
                "structured_schemas": {t: compact.response_schema(contexts[TASKS[0]], t)
                                       for t in (*TASKS, "partner_brief")},
                "compact_targets": {t: compact.compact_target(expected[t], contexts[t], t) for t in TASKS}}
        groups[group].append(case)
    cases = []
    for group, candidates in groups.items():
        if len(candidates) < args.per_group:
            raise ValueError(f"Not enough cases in {group}")
        candidates.sort(key=lambda c: (len(json.dumps(c["context"], ensure_ascii=False)), c["id"]))
        cases.extend(candidates[(i + 1) * len(candidates) // (args.per_group + 1)] for i in range(args.per_group))
    save_json(args.output / "probe.json", {
        "version": compact.VERSION, "base_partner_prompt_version": compact.BASE_PROMPT_VERSION,
        "dataset": dataset_metadata(args.data), "split": "validation", "cases": cases,
        "selection": "Past-observation coverage: no/one/multiple axis-or-handle changes; middle-sized inputs per group",
        "hypothesis_labels": "Not available. No intent/effect ground truth is synthesized. No future records used."})
    examples = ["# Compact partner probe", "", "Past-only observation labels. Intent/effect have no reference labels.", ""]
    for case in cases:
        examples.extend([f"## {case['group']}", case["id"], ""])
        for task in TASKS:
            examples.extend([f"### {task}", "```json", json.dumps(case["compact_targets"][task], ensure_ascii=False, indent=2), "```", ""])
    (args.output / "examples.md").write_text("\n".join(examples), encoding="utf-8")
    print(f"Prepared {len(cases)} windows: {args.output / 'probe.json'}")


def request_payload(job, generation_config, max_tokens):
    payload = completion_payload(job, generation_config, max_tokens)
    if job["mode"] != "full":
        payload["structured_outputs"] = {"json": job["case"]["structured_schemas"][job["task"]]}
    return payload


def assess(raw, case, task, mode, truncated):
    expected = case["expected"]
    try:
        value = json.loads(raw)
        decoded = value if mode == "full" else compact.decode(value, case["context"], task)
        if mode == "brief":
            action = compact.evaluate_facts(decoded["action"], expected[TASKS[0]], TASKS[0], truncated)
            response = compact.evaluate_facts(decoded["response"], expected[TASKS[1]], TASKS[1], truncated)
            return {"format_valid": not truncated, "decoded": decoded,
                    "facts_correct": action["factual_score"]["facts_correct"] and response["factual_score"]["facts_correct"],
                    "primitive_facts_correct": action["primitive_facts_correct"] and response["primitive_facts_correct"],
                    "scores": {TASKS[0]: action, TASKS[1]: response},
                    "hypothesis_accuracy": None, "hypothesis_review_required": True}
        result = compact.evaluate_facts(decoded, expected[task], task, truncated)
        return {"format_valid": (result["factual_score"]["format_valid"] if mode == "full" else not truncated),
                "decoded": decoded, "facts_correct": result["factual_score"]["facts_correct"],
                "primitive_facts_correct": result["primitive_facts_correct"], "scores": {task: result}}
    except json.JSONDecodeError as exc:
        return {"format_valid": False, "facts_correct": False, "primitive_facts_correct": False,
                "error_kind": "invalid_json", "error": str(exc)}
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        if mode == "full":
            original = score_response(raw, expected[task], task, truncated)
        else:
            original = None
        return {"format_valid": False, "facts_correct": False, "primitive_facts_correct": False,
                "error_kind": "invalid_contract", "error": str(exc), "original_score": original}


def benchmark(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use python, not torchrun")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new results directory")
    probe = json.loads(args.probe.read_text("utf-8"))
    if probe["version"] != compact.VERSION or probe["base_partner_prompt_version"] != compact.BASE_PROMPT_VERSION:
        raise ValueError("Probe and protocol versions disagree")
    deployment = json.loads((args.model / "deployment.json").read_text("utf-8"))
    if deployment["deployment"] != "bf16_merged":
        raise ValueError("Use the already exported BF16 merged model")
    tokenizer = tokenizer_for(str(args.model), None)
    max_new_tokens = deployment["source_config"]["max_new_tokens"]
    max_length = deployment["source_config"]["max_length"]
    jobs = []
    for index, case in enumerate(probe["cases"]):
        for mode in MODES:
            tasks = ("partner_brief",) if mode == "brief" else TASKS
            for task in tasks:
                messages = case["brief_messages"] if mode == "brief" else case[mode + "_messages"][task]
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                if len(ids) + max_new_tokens > max_length:
                    raise ValueError("Prompt plus original generation budget exceeds max length; do not truncate")
                jobs.append({"case_index": index, "case": case, "mode": mode, "task": task, "input_ids": ids})
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = server_command(args.model.resolve(), port, max_length, args.gpu_memory_utilization)
    base_url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    environment = dict(os.environ)
    environment.pop("VLLM_API_KEY", None)
    log_path = args.output / "server.log"
    save_json(args.output / "run.json", {"version": compact.VERSION, "probe": str(args.probe.resolve()),
              "vllm_version": importlib.metadata.version("vllm"), "command": command,
              "max_new_tokens": max_new_tokens, "enable_thinking": False, "prefix_caching": False,
              "structured_outputs": {"full": False, "compact": True, "brief": True},
              "hypothesis_labels_available": False, "note": "Same evidence/weights; prompts and output contracts intentionally differ."})
    print(f"Starting vLLM; log: {log_path}", flush=True)
    predictions = []
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=os.name != "nt")
        try:
            wait_ready(process, opener, base_url, args.startup_timeout, log_path)
            # Warm each contract once; prefix caching remains disabled for measurements.
            for job in jobs[:5]:
                stream_completion(opener, base_url, request_payload(job, deployment["generation_config"], 8), args.request_timeout)
            with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
                for job in jobs:
                    result = stream_completion(opener, base_url, request_payload(
                        job, deployment["generation_config"], max_new_tokens), args.request_timeout)
                    raw = tokenizer.decode(result["generated_token_ids"], skip_special_tokens=True).strip()
                    result.update(case_id=job["case"]["id"], group=job["case"]["group"], mode=job["mode"],
                                  task=job["task"], raw_response=raw,
                                  assessment=assess(raw, job["case"], job["task"], job["mode"], result["finish_reason"] == "length"))
                    predictions.append(result)
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    print(f"{len(predictions)}/{len(jobs)} {job['mode']} {job['task']}: "
                          f"{result['latency_s']:.2f}s {result['generated_tokens']} tokens "
                          f"facts={result['assessment']['facts_correct']}", flush=True)
        except BaseException as exc:
            save_json(args.output / "failure.json", {"error": str(exc), "server_log": str(log_path.resolve())})
            raise
        finally:
            stop_server(process)
    modes = []
    for mode in MODES:
        selected = [p for p in predictions if p["mode"] == mode]
        windows = [[p for p in selected if p["case_id"] == c["id"]] for c in probe["cases"]]
        modes.append({"mode": mode, "requests": len(selected), "windows": len(windows),
                      "requests_per_window": len(windows[0]),
                      "window_latency_median_s": statistics.median(sum(p["latency_s"] for p in w) for w in windows),
                      "window_output_tokens_mean": sum(p["generated_tokens"] for p in selected) / len(windows),
                      "window_input_tokens_mean": sum(p["input_tokens"] for p in selected) / len(windows),
                      "structured_output": mode != "full",
                      "format_valid_requests": sum(p["assessment"]["format_valid"] for p in selected),
                      "invalid_json_requests": sum(p["assessment"].get("error_kind") == "invalid_json" for p in selected),
                      "invalid_contract_requests": sum(p["assessment"].get("error_kind") == "invalid_contract" for p in selected),
                      "both_observations_correct_windows": sum(all(p["assessment"]["facts_correct"] for p in w) for w in windows),
                      "primitive_correct_windows": sum(all(p["assessment"]["primitive_facts_correct"] for p in w) for w in windows)})
    save_json(args.output / "comparison.json", {"version": compact.VERSION, "modes": modes,
              "interpretation": "Small development probe. Full/compact each make two serial requests; brief makes one. "
                                "Compact/brief additionally use named objects and JSON-schema-constrained generation. "
                                "Primitive metrics omit deterministic metadata/arithmetic in all modes. "
                                "No forecast endpoint score. Intent/effect hypotheses have no reference accuracy."})
    review = ["# Partner understanding review", "", "Intent/effect below are model hypotheses, not annotations.", ""]
    for case in probe["cases"]:
        result = next(p for p in predictions if p["case_id"] == case["id"] and p["mode"] == "brief")
        assessment = result["assessment"]
        shown = (json.dumps(assessment["decoded"], ensure_ascii=False, indent=2)
                 if "decoded" in assessment else result["raw_response"])
        review.extend(["## " + case["group"], case["id"], "", "### Recorded past observations", "```json",
                       json.dumps(case["expected"], ensure_ascii=False, indent=2), "```", "### Model joint brief", "```json",
                       shown, "```", "Format valid: " + str(assessment["format_valid"]),
                       "Observation facts correct: " + str(assessment["facts_correct"]),
                       "Parse error: " + assessment.get("error", "none"),
                       "Review: Do the cited observations support the interpretation? References do not establish intent or causality.", ""])
    (args.output / "review.md").write_text("\n".join(review), encoding="utf-8")
    print(json.dumps(modes, ensure_ascii=False, indent=2))
    print(f"Report: {args.output.resolve() / 'comparison.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--data", required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--per-group", type=int, default=1)
    bench = subs.add_parser("benchmark")
    bench.add_argument("--probe", type=Path, required=True)
    bench.add_argument("--model", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--gpu-memory-utilization", type=float, default=.90)
    bench.add_argument("--startup-timeout", type=float, default=600)
    bench.add_argument("--request-timeout", type=float, default=180)
    args = parser.parse_args()
    if args.command == "prepare" and args.per_group < 1:
        parser.error("per-group must be positive")
    if args.command == "benchmark" and not 0 < args.gpu_memory_utilization < 1:
        parser.error("gpu-memory-utilization must be between zero and one")
    {"prepare": prepare, "benchmark": benchmark}[args.command](args)


if __name__ == "__main__":
    main()
