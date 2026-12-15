"""Batch validation of full/compact protocols, then a frozen core-test evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
from urllib.request import ProxyHandler, build_opener

import compact_partner_protocol as compact
from common import (CONTRACT_VERSION, PROMPT_VERSION, dataset_metadata, load_data, prompt_messages,
                    read_jsonl, save_json, score_response, summarize_predictions)
from deploy_vllm import completion_payload, server_command, stop_server, stream_completion, wait_ready
from partner_protocol import number
from probe_partner_compact import assess
from run import tokenizer_for


VERSION = "partner-protocol-batch-v2"
PARTNER_TASKS = ("partner_action", "partner_response")
VALIDATION_MODES = ("full", "compact")
DEFAULT_MAX_LENGTH = 9216


def selected_pairs(rows, meta, stage):
    split = "validation" if stage == "validation" else "test"
    return [(row, item) for row, item in zip(rows[split], meta[split])
            if item["task"] in PARTNER_TASKS or stage == "test" and item["task"] != "partner_forecast"]


def encode_job(tokenizer, row, meta, mode, max_length, max_new_tokens):
    effective = "compact" if mode == "compact" and meta["task"] in PARTNER_TASKS else "full"
    context = json.loads(row["prompt"][-1]["content"])
    messages = compact.messages(context, meta["task"]) if effective == "compact" else prompt_messages(row, meta["task"])
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if len(ids) + max_new_tokens > max_length:
        raise ValueError(f"{meta['id']}: {len(ids)} input tokens + {max_new_tokens} budget exceeds {max_length}; do not truncate")
    return {"input_ids": ids, "meta": meta, "context": context, "mode": mode,
            "effective_protocol": effective,
            "schema": compact.response_schema(context, meta["task"]) if effective == "compact" else None}


def payload_for(job, generation_config, max_tokens):
    payload = completion_payload(job, generation_config, max_tokens)
    if job["schema"] is not None:
        payload["structured_outputs"] = {"json": job["schema"]}
    return payload


def observation_coverage(actual, expected, task):
    if task not in PARTNER_TASKS:
        return None
    facts = actual.get("facts") if isinstance(actual, dict) else None
    if not isinstance(facts, dict):
        return {"controls_evaluable": False, "states_evaluable": False}
    truth = expected["facts"]
    changes = facts.get("changed_controls")
    result = {"controls_evaluable": isinstance(changes, list), "states_evaluable": False}
    if isinstance(changes, list):
        observed = {v.get("control") for v in changes if isinstance(v, dict) and isinstance(v.get("control"), str)} if task == "partner_action" else {
            v for v in changes if isinstance(v, str)}
        wanted = {v["control"] for v in truth["changed_controls"]} if task == "partner_action" else set(truth["changed_controls"])
        result.update(missing_changed_controls=sorted(wanted - observed), extra_changed_controls=sorted(observed - wanted))
    if task == "partner_response" and isinstance(facts.get("state_changes"), list) and isinstance(facts.get("unavailable_states"), list):
        states = facts["state_changes"]
        declared = {v["field"] for v in states if isinstance(v, dict) and isinstance(v.get("field"), str)}
        unavailable = {v for v in facts["unavailable_states"] if isinstance(v, str)}
        present = set()
        for state in truth["state_changes"]:
            matches = [v for v in states if isinstance(v, dict) and v.get("field") == state["field"]]
            if len(matches) == 1 and number(matches[0].get("start")) and number(matches[0].get("current")):
                present.add(state["field"])
        wanted = {v["field"] for v in truth["state_changes"]}
        result.update(states_evaluable=True, expected_state_values=len(wanted), present_state_values=len(present),
                      missing_state_values=sorted(wanted - present),
                      unexplained_state_omissions=sorted(set(compact.STATE_ORDER) - declared - unavailable),
                      contradictory_state_declarations=sorted(declared & unavailable))
    return result


def score_result(raw, meta, context, effective, truncated):
    task, expected = meta["task"], meta["expected"]
    if task in PARTNER_TASKS:
        assessment = assess(raw, {"context": context, "expected": {task: expected}}, task, effective, truncated)
        score = assessment.get("scores", {}).get(task, {}).get("factual_score")
        if score is None:
            score = score_response(raw, expected, task, truncated)
            if effective == "compact":
                score.update(json_valid=False, format_valid=False, facts_correct=False, correct=False, status_correct=False)
                score["errors"].append("compact_decode_error:" + assessment.get("error", "unknown"))
        actual = assessment.get("decoded")
        if actual is None and effective == "full":
            try:
                actual = json.loads(raw)
            except ValueError:
                pass
        return {"score": score, "primitive_facts_correct": assessment["primitive_facts_correct"],
                "decoded": actual, "decode_error": assessment.get("error"),
                "coverage": observation_coverage(actual, expected, task)}
    return {"score": score_response(raw, expected, task, truncated), "primitive_facts_correct": None,
            "decoded": None, "decode_error": None, "coverage": None}


def percentiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"p50": statistics.median(ordered), "p95": ordered[math.ceil(.95 * len(ordered)) - 1]}


def model_numeric_metrics(predictions):
    expected = covered = correct = 0
    for p in predictions:
        facts = p["expected"]["facts"]
        paths = []
        if p["task"] == "partner_action":
            for item in facts["changed_controls"]:
                paths.extend("facts.changed_controls." + item["control"] + "." + key
                             for key in ("delta", "first_change_at_s"))
            paths.extend("facts.command_activity." + item["control"] + ".last_nonidle_at_s"
                         for item in facts["command_activity"] if number(item["last_nonidle_at_s"]))
        elif p["task"] == "partner_response":
            for item in facts["state_changes"]:
                paths.extend("facts.state_changes." + item["field"] + "." + key for key in ("start", "current"))
        expected += len(paths)
        for path in paths:
            error = p["score"]["numeric_errors"].get(path)
            if error is not None:
                covered += 1
                correct += error["absolute_error"] <= error["tolerance"] and not p["score"]["truncated"]
    return {"expected_fields": expected, "covered_fields": covered, "correct_fields": correct,
            "coverage_rate": covered / expected if expected else None,
            "correct_rate": correct / expected if expected else None,
            "note": "Model-emitted control delta/event time and state start/current only; excludes input-guarded membership/availability and derived arithmetic. Missing numeric slots remain failures."}


def load_full_reference(directory, pairs, source, data_info, engine_version, max_length):
    run = json.loads((directory / "run.json").read_text("utf-8"))
    comparison = json.loads((directory / "comparison.json").read_text("utf-8"))
    if (not comparison.get("complete") or run.get("stage") != "validation"
            or run.get("source_config") != source or run.get("dataset") != data_info
            or run.get("vllm_version") != engine_version or run.get("max_length") != max_length
            or run.get("max_new_tokens") != source["max_new_tokens"]
            or run.get("base_partner_prompt_version") != compact.BASE_PROMPT_VERSION):
        raise ValueError("Full reference must be a complete matching validation run with unchanged weights/data/full prompt/engine/budgets")
    records = [p for p in read_jsonl(directory / "predictions.jsonl") if p["mode"] == "full"]
    wanted = {item["id"]: item["expected"] for _, item in pairs}
    if (len(records) != len(wanted) or len({p["id"] for p in records}) != len(records)
            or {p["id"] for p in records} != set(wanted)
            or any(p["expected"] != wanted[p["id"]] or p.get("effective_protocol") != "full" for p in records)):
        raise ValueError("Full reference IDs/labels/protocol do not match the selected validation examples")
    return [{**p, "reused_from": str(directory.resolve())} for p in records]


def summarize_mode(predictions):
    result = summarize_predictions(predictions)
    primitive = [p for p in predictions if p["primitive_facts_correct"] is not None]
    result["primitive_facts"] = {"n": len(primitive), "correct": sum(p["primitive_facts_correct"] for p in primitive),
                                 "rate": sum(p["primitive_facts_correct"] for p in primitive) / len(primitive) if primitive else None}
    result["model_numeric_fields"] = model_numeric_metrics(predictions)
    controls = [p["coverage"] for p in predictions if p["coverage"] and p["coverage"]["controls_evaluable"]]
    states = [p["coverage"] for p in predictions if p["coverage"] and p["coverage"]["states_evaluable"]]
    expected_values = sum(c["expected_state_values"] for c in states)
    result["coverage"] = {
        "control_members_evaluable_requests": len(controls),
        "missing_control_requests": sum(bool(c["missing_changed_controls"]) for c in controls),
        "extra_control_requests": sum(bool(c["extra_changed_controls"]) for c in controls),
        "missing_controls_by_name": dict(Counter(n for c in controls for n in c["missing_changed_controls"])),
        "state_values_evaluable_requests": len(states), "expected_state_values": expected_values,
        "present_state_values": sum(c["present_state_values"] for c in states),
        "state_value_coverage_rate": sum(c["present_state_values"] for c in states) / expected_values if expected_values else None,
        "missing_states_by_name": dict(Counter(n for c in states for n in c["missing_state_values"])),
        "unexplained_state_omission_requests": sum(bool(c["unexplained_state_omissions"]) for c in states),
        "contradictory_state_requests": sum(bool(c["contradictory_state_declarations"]) for c in states),
        "note": "Coverage is presence, not numeric accuracy; malformed outputs are excluded and counted separately by format metrics."}
    windows = defaultdict(list)
    for p in primitive:
        windows[(p["session_id"], p["clip_id"], p["source_seq"], p["as_of_s"])].append(p)
    pairs = [w for w in windows.values() if len(w) == 2 and {p["task"] for p in w} == set(PARTNER_TASKS)]
    result["observation_windows"] = {
        "paired_windows": len(pairs), "unpaired_windows": len(windows) - len(pairs),
        "both_observations_correct": sum(all(p["score"]["facts_correct"] for p in w) for w in pairs),
        "primitive_correct": sum(all(p["primitive_facts_correct"] for p in w) for w in pairs),
        "serial_latency_s": percentiles([sum(p["latency_s"] for p in w) for w in pairs]),
        "output_tokens_mean": statistics.mean(sum(p["generated_tokens"] for p in w) for w in pairs) if pairs else None,
        "note": "Sum of the two serial request latencies per matched acquisition window; not voice-to-action latency."}
    result["first_token_latency_s"] = percentiles([p["first_token_latency_s"] for p in predictions])
    decode_s = sum(p["decode_s"] for p in predictions)
    result["decode_tokens_per_second"] = sum(p["decode_tokens"] for p in predictions) / decode_s if decode_s else None
    return result


def make_comparison(predictions, modes):
    metrics = {mode: summarize_mode([p for p in predictions if p["mode"] == mode]) for mode in modes}
    summaries = []
    for mode, m in metrics.items():
        summaries.append({"mode": mode, "requests": m["overall"]["n"],
                          "reused_predictions": sum("reused_from" in p for p in predictions if p["mode"] == mode),
                          "facts_correct_rate": m["overall"]["facts_correct_rate"],
                          "format_valid_rate": m["overall"]["format_valid_rate"],
                          "primitive_facts_correct_rate": m["primitive_facts"]["rate"],
                          "model_numeric_fields": m["model_numeric_fields"],
                          "generation_latency_s": m["generation_latency_s"],
                          "response_tokens_mean": m["response_tokens_mean"],
                          "observation_windows": m["observation_windows"], "coverage": m["coverage"],
                          "by_task": m["by_group"]["task"]})
    paired = None
    if len(modes) == 2:
        by_mode = {mode: {p["id"]: p for p in predictions if p["mode"] == mode} for mode in modes}
        full, short = by_mode["full"], by_mode["compact"]
        if set(full) != set(short) or any(full[k]["expected"] != short[k]["expected"] for k in full):
            raise ValueError("Protocol comparison requires the same IDs and labels")
        paired = {"n": len(full),
                  "improved_ids": [k for k in full if not full[k]["score"]["facts_correct"] and short[k]["score"]["facts_correct"]],
                  "regressed_ids": [k for k in full if full[k]["score"]["facts_correct"] and not short[k]["score"]["facts_correct"]],
                  "primitive_improved_ids": [k for k in full if not full[k]["primitive_facts_correct"] and short[k]["primitive_facts_correct"]],
                  "primitive_regressed_ids": [k for k in full if full[k]["primitive_facts_correct"] and not short[k]["primitive_facts_correct"]]}
    return metrics, {"modes": summaries, "paired": paired}


def run_evaluation(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use python, not torchrun")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory; existing results are not overwritten")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("gpu-memory-utilization must be between zero and one")
    deployment = json.loads((args.model / "deployment.json").read_text("utf-8"))
    if deployment["deployment"] != "bf16_merged":
        raise ValueError("Use the already exported BF16 merged model")
    source = deployment["source_config"]
    if source["contract_version"] != CONTRACT_VERSION or source["prompt_version"] != PROMPT_VERSION or source.get("partner_prompt_version") != compact.BASE_PROMPT_VERSION:
        raise ValueError("Exported adapter and current frozen QA prompt versions disagree")
    rows, meta = load_data(args.data)
    data_info = dataset_metadata(args.data)
    pairs = selected_pairs(rows, meta, args.stage)
    if not pairs:
        raise ValueError("No examples selected")
    version = importlib.metadata.version("vllm")
    max_length = args.max_model_len or DEFAULT_MAX_LENGTH
    max_new_tokens = source["max_new_tokens"]
    validation_source = None
    if args.stage == "test":
        validation_source = str(args.validation_results.resolve())
        validated = json.loads((args.validation_results / "run.json").read_text("utf-8"))
        comparison = json.loads((args.validation_results / "comparison.json").read_text("utf-8"))
        if (not comparison.get("complete") or validated.get("stage") != "validation"
                or validated.get("version") != VERSION or validated.get("compact_protocol_version") != compact.VERSION
                or validated.get("source_config") != source or validated.get("dataset") != data_info
                or validated.get("vllm_version") != version):
            raise ValueError("Test requires a complete validation comparison with the same data, weights, prompts, and engine version")
        if args.max_model_len is not None and args.max_model_len != validated["max_length"]:
            raise ValueError("Keep the validated max-model-len for the frozen test run")
        max_length = validated["max_length"]
    modes = VALIDATION_MODES if args.stage == "validation" else (args.protocol,)
    reused = []
    reference = getattr(args, "reuse_full", None)
    if reference:
        reused = load_full_reference(reference, pairs, source, data_info, version, max_length)
    inference_modes = ("compact",) if reference else modes
    print(f"Selected {len(pairs)} {args.stage} examples; {len(pairs) * len(inference_modes)} new requests; "
          f"{len(reused)} reused full results; encoding prompts...", flush=True)
    tokenizer = tokenizer_for(str(args.model), None)
    jobs = []
    for row, item in pairs:
        for mode in inference_modes:
            jobs.append(encode_job(tokenizer, row, item, mode, max_length, max_new_tokens))
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = server_command(args.model.resolve(), port, max_length, args.gpu_memory_utilization)
    opener = build_opener(ProxyHandler({}))
    environment = dict(os.environ)
    environment.pop("VLLM_API_KEY", None)
    base_url, log_path = f"http://127.0.0.1:{port}", args.output / "server.log"
    run = {"version": VERSION, "stage": args.stage, "dataset": data_info, "source_config": source,
           "compact_protocol_version": compact.VERSION, "base_partner_prompt_version": compact.BASE_PROMPT_VERSION,
           "model": str(args.model.resolve()), "vllm_version": version, "command": command,
           "max_length": max_length, "max_new_tokens": max_new_tokens, "modes": list(modes),
           "inference_modes": list(inference_modes), "reused_predictions": len(reused),
           "full_reference": str(reference.resolve()) if reference else None,
           "n_predictions_expected": len(jobs) + len(reused),
           "n_examples": len(pairs), "n_requests": len(jobs), "task_counts": dict(Counter(m["task"] for _, m in pairs)),
           "example_ids": [m["id"] for _, m in pairs], "validation_source": validation_source,
           "do_sample": False, "enable_thinking": False, "prefix_caching": False,
           "compact_applies_to": list(PARTNER_TASKS), "forecast_excluded": True,
           "input_contract_guards": "compact v3: input-derived event eligibility and quality masks; no gold values in generation constraints",
           "timing": "Client-observed localhost HTTP generation latency. Loading/compilation/warmups/tokenization/scoring excluded."}
    save_json(args.output / "run.json", run)
    predictions = list(reused)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=os.name != "nt")
        try:
            run["startup_s"] = wait_ready(process, opener, base_url, args.startup_timeout, log_path)
            warmed = set()
            for job in jobs:
                key = (job["meta"]["task"], job["effective_protocol"], json.dumps(job["schema"], sort_keys=True))
                if key not in warmed:
                    print(f"Warmup {key[0]} / {key[1]} (excluded)", flush=True)
                    stream_completion(opener, base_url, payload_for(job, deployment["generation_config"], 8), args.request_timeout)
                    warmed.add(key)
            run["warmup_requests"] = len(warmed)
            save_json(args.output / "run.json", run)
            with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
                for record in reused:
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                for index, job in enumerate(jobs, 1):
                    result = stream_completion(opener, base_url, payload_for(job, deployment["generation_config"], max_new_tokens), args.request_timeout)
                    raw = tokenizer.decode(result["generated_token_ids"], skip_special_tokens=True).strip()
                    item = job["meta"]
                    result.update(id=item["id"], session_id=item["session_id"], task=item["task"],
                                  expected=item["expected"], mode=job["mode"], effective_protocol=job["effective_protocol"],
                                  raw_response=raw, question=job["context"]["question"],
                                  clip_id=item.get("clip_id"), source_seq=item.get("source_seq"), as_of_s=item["as_of_s"])
                    result.update(score_result(raw, item, job["context"], job["effective_protocol"], result["finish_reason"] == "length"))
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    predictions.append(result)
                    print(f"{index}/{len(jobs)} {job['mode']} {item['task']} "
                          f"facts={result['score']['facts_correct']} {result['latency_s']:.2f}s {result['generated_tokens']} tokens", flush=True)
            metrics, comparison = make_comparison(predictions, modes)
            for mode, values in metrics.items():
                save_json(args.output / mode / "metrics.json", values)
            failures = [p for p in predictions if not p["score"]["facts_correct"] or not p["score"]["format_valid"]]
            with (args.output / "errors.jsonl").open("w", encoding="utf-8") as handle:
                for failure in failures:
                    handle.write(json.dumps(failure, ensure_ascii=False, allow_nan=False) + "\n")
            comparison.update(version=VERSION, stage=args.stage, complete=len(predictions) == len(jobs) + len(reused),
                              n_examples=len(pairs), n_requests=len(jobs), n_predictions=len(predictions),
                              reused_predictions=len(reused),
                              note="Fixed labels/tolerances. Compact changes prompts and uses JSON-schema constraints; primitive metrics remove derived fields, not schema effects. "
                                   "V3 membership/availability guards are input-derived system contributions; model_numeric_fields reports emitted values separately. "
                                   "Reused full accuracy remains paired; reused latency is a historical cross-run comparison. "
                                   "Window latency sums two requests. No intent/effect accuracy or flight-control claim.")
            save_json(args.output / "comparison.json", comparison)
            print(json.dumps(comparison["modes"], ensure_ascii=False, indent=2))
            print(f"Report: {args.output.resolve() / 'comparison.json'}")
        except BaseException as exc:
            save_json(args.output / "failure.json", {"error": str(exc), "completed_requests": len(predictions) - len(reused),
                      "reused_predictions": len(reused), "server_log": str(log_path.resolve())})
            raise
        finally:
            stop_server(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("validation", "test"):
        sub = stages.add_parser(stage)
        sub.add_argument("--data", default="data")
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--max-model-len", type=int)
        sub.add_argument("--gpu-memory-utilization", type=float, default=.90)
        sub.add_argument("--startup-timeout", type=float, default=600)
        sub.add_argument("--request-timeout", type=float, default=180)
        if stage == "validation":
            sub.add_argument("--reuse-full", type=Path, help="Reuse the unchanged full arm; generate compact only")
        if stage == "test":
            sub.add_argument("--protocol", choices=VALIDATION_MODES, required=True)
            sub.add_argument("--validation-results", type=Path, required=True)
    run_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
