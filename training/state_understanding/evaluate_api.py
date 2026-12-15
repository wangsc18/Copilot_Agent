"""Evaluate the configured API on the same state QA prompts as local models."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from urllib.parse import urlsplit

from openai import APIError, OpenAI

from common import (CONTRACT_VERSION, PROMPT_VERSION, CONTRACTS, dataset_metadata, evaluation_pairs,
                    load_data, prompt_messages, read_jsonl, save_json,
                    score_response, summarize_predictions)
from joint_protocol import SCHEMAS as JOINT_SCHEMAS
from partner_protocol import SCHEMAS as PARTNER_SCHEMAS
import partner_protocol
from reasoning_protocol import SCHEMAS as REASONING_SCHEMAS, response_schema as reasoning_schema
import reasoning_protocol


def load_api_env(path):
    # Match the project's simple KEY=VALUE files without importing the UI runtime.
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in {"OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"}:
            os.environ.setdefault(key, value.strip().strip("\"'"))


def evaluate_one(client, model, row, provenance, max_tokens, overrides, input_condition=None, transport="chat"):
    start = time.perf_counter()
    try:
        messages = prompt_messages(row, provenance["task"], input_condition)
        if transport == "responses":
            options = {}
            if provenance["task"] in REASONING_SCHEMAS:
                options["text"] = {"format": {"type": "json_schema", "name": provenance["task"],
                                               "schema": reasoning_schema(provenance["task"])}}
            response = client.responses.create(
                model=model, input=messages, temperature=0.0, max_output_tokens=max_tokens,
                store=False, **options, **overrides)
            text = response.output_text or ""
            original_usage = response.usage.model_dump() if response.usage else {}
            usage = ({"prompt_tokens": original_usage["input_tokens"],
                      "completion_tokens": original_usage["output_tokens"],
                      "total_tokens": original_usage["total_tokens"]} if original_usage else {})
            incomplete = getattr(response.incomplete_details, "reason", None)
            finish = "length" if incomplete == "max_output_tokens" else "stop" if response.status == "completed" else response.status
            api = {"ok": response.status in ("completed", "incomplete"), "finish_reason": finish,
                   "returned_model": response.model, "usage": usage, "raw_usage": original_usage,
                   "reasoning_chars": sum(len(part.text or "") for item in response.output if item.type == "reasoning"
                                          for part in getattr(item, "content", []) if hasattr(part, "text"))}
            if not api["ok"]:
                api["error_type"] = "ResponseNotCompleted"
        else:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.0, max_tokens=max_tokens, **overrides)
            choice = response.choices[0]
            text = choice.message.content or ""
            usage = response.usage.model_dump() if response.usage else {}
            api = {"ok": True, "finish_reason": choice.finish_reason,
                   "returned_model": response.model, "usage": usage,
                   "reasoning_chars": len(getattr(choice.message, "reasoning_content", None) or "")}
    except APIError as exc:
        # Error strings can include request URLs; record only the type/status.
        text, usage = "", {}
        api = {"ok": False, "error_type": type(exc).__name__,
               "http_status": getattr(exc, "status_code", None), "finish_reason": None, "usage": usage}
    elapsed = time.perf_counter() - start
    score = score_response(text.strip(), provenance["expected"], provenance["task"],
                           truncated=api["finish_reason"] == "length")
    return {"id": provenance["id"], "split_row": provenance["split_row"],
            "session_id": provenance["session_id"], "task": provenance["task"],
            "question": json.loads(row["prompt"][-1]["content"])["question"],
            "expected": provenance["expected"], "raw_response": text,
            "latency_s": elapsed, "generated_tokens": usage.get("completion_tokens", 0),
            "api": api, "score": score}


def write_results(output, predictions, run):
    predictions = sorted(predictions, key=lambda p: p["split_row"])
    metrics = summarize_predictions(predictions)
    metrics["request_latency_s"] = metrics.pop("generation_latency_s")
    success = [p for p in predictions if p["api"]["ok"]]
    metrics.update(
        completed=len(predictions), planned=run["n"], complete=len(predictions) == run["n"],
        api_successes=len(success), api_failures=len(predictions) - len(success),
        api_errors=dict(Counter(p["api"].get("error_type") for p in predictions if not p["api"]["ok"])),
        returned_models=dict(Counter(p["api"]["returned_model"] for p in success)),
        usage_totals={key: sum(p["api"]["usage"].get(key, 0) or 0 for p in predictions)
                      for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        usage_missing=sum(not p["api"]["usage"] for p in predictions),
        note="API wall time includes network/provider queue. Format and factual scores are separate; prose checks flag explicit contradictions only. No JSON-mode constraint, retries or answer repair.")
    if success:
        metrics["api_success_only"] = summarize_predictions(success)["overall"]
    if run.get("transport") == "responses":
        metrics["note"] = "Responses API wall time; same prompts/scorer and task-wide JSON schemas as the local reasoning run. No answer repair/retries or per-example reference constraints. Legacy tasks remain unconstrained text."
    metrics["by_observation_scope"] = {}
    scopes = {"state_only": [p for p in predictions if p["task"] not in JOINT_SCHEMAS and p["task"] not in PARTNER_SCHEMAS and p["task"] not in REASONING_SCHEMAS],
              "state_control": [p for p in predictions if p["task"] in JOINT_SCHEMAS],
              "partner_" + (run.get("input_condition") or "state_control"): [p for p in predictions if p["task"] in PARTNER_SCHEMAS],
              "reasoning_state_control": [p for p in predictions if p["task"] in REASONING_SCHEMAS]}
    for name, subset in scopes.items():
        if subset:
            metrics["by_observation_scope"][name] = summarize_predictions(subset)["overall"]
    save_json(output / "metrics.json", metrics)
    with (output / "errors.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "task", "question", "errors", "expected", "raw_response"])
        for p in predictions:
            if not p["score"]["correct"]:
                writer.writerow([p["id"], p["task"], p["question"], "; ".join(p["score"]["errors"]),
                                 json.dumps(p["expected"], ensure_ascii=False), p["raw_response"]])
    lines = ["# API Observation QA Baseline", "", f"Model: `{run['model']}`",
             f"Split: {run['split']}; completed: {len(predictions)}/{run['n']}", "",
             "| Task | N | Facts correct | Format valid | No detected prose conflict + correct facts |", "| --- | ---: | ---: | ---: | ---: |"]
    for task, group in metrics["by_group"]["task"].items():
        lines.append(f"| {task} | {group['n']} | {group['facts_correct_rate']:.1%} | {group['format_valid_rate']:.1%} | {group['correct_rate']:.1%} |")
    overall = metrics["overall"]
    lines += ["", f"Required facts match: {overall['facts_correct_rate']:.1%}",
              f"Format compliance: {overall['format_valid_rate']:.1%}",
              f"Facts match with no detected prose conflict: {overall['correct_rate']:.1%}",
              f"Detected prose conflicts: {overall['prose_conflict_rate']:.1%}; phrase-check coverage: {overall['prose_checked_rate']:.1%}",
              f"Task macro accuracy: {metrics['task_macro_correct']:.1%}",
              f"Valid JSON/schema: {overall['json_valid_rate']:.1%}",
              f"API failures: {metrics['api_failures']}; truncated: {overall['truncated_rate']:.1%}",
              f"Request latency: {json.dumps(metrics['request_latency_s'])}",
              f"Token usage: {json.dumps(metrics['usage_totals'])}", "",
              f"These are correlated windows, not independent flights. Evaluated sessions: {len({p['session_id'] for p in predictions})}.",
              "Inspect errors.csv and predictions.jsonl for prose/fact consistency and task-specific failures.",
              "Structured factual scores do not establish flight-control or planning ability."]
    lines += ["", "## Separate Input Groups", "",
              "| Group | N | Facts correct | Format valid |", "| --- | ---: | ---: | ---: |"]
    for name, group in metrics["by_observation_scope"].items():
        lines.append(f"| {name} | {group['n']} | {group['facts_correct_rate']:.1%} | {group['format_valid_rate']:.1%} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="outputs/state_understanding/vr_v2", type=Path)
    parser.add_argument("--env-file", default=".env", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--ids-file", type=Path, help="Fixed example IDs, e.g. a training-side calibration panel")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-new-examples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=sorted(CONTRACTS))
    parser.add_argument("--input-condition", choices=("state_control", "state_only"))
    parser.add_argument("--transport", choices=("chat", "responses"), default="chat",
                        help="responses enables the same task-wide JSON schemas as reasoning vLLM evaluation")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout <= 0 or args.max_new_tokens < 1 or (args.max_new_examples is not None and args.max_new_examples < 1):
        parser.error("Workers, timeout and limits must be positive")
    load_api_env(args.env_file)
    model = args.model or os.getenv("OPENAI_MODEL")
    if not model or not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_MODEL and OPENAI_API_KEY must be configured")
    base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    address = urlsplit(base_url)
    overrides = {"extra_body": {"thinking": {"type": "disabled"}}} if "deepseek" in model.lower() or address.hostname == "api.deepseek.com" else {}
    if args.transport == "responses":
        overrides = {"reasoning": {"effort": "none"}}
    rows, meta = load_data(args.data)
    pairs = evaluation_pairs(rows, meta, args.split, args.tasks, args.input_condition)
    selected_ids = None
    if args.ids_file:
        selected_ids = json.loads(args.ids_file.read_text("utf-8"))
        available = {m["id"] for _, m in pairs}
        if (not isinstance(selected_ids, list) or not selected_ids
                or any(not isinstance(v, str) for v in selected_ids)
                or len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= available):
            raise ValueError("ID selection must be unique and belong to the requested split/tasks")
        chosen = set(selected_ids)
        pairs = [(row, m) for row, m in pairs if m["id"] in chosen]
    run = {"backend": "api", "model": model, "endpoint": (address.hostname or "") + address.path,
           "split": args.split, "n": len(pairs), "contract_version": CONTRACT_VERSION,
           "prompt_version": PROMPT_VERSION,
           **dataset_metadata(args.data), "tasks": args.tasks, "input_condition": args.input_condition,
           "selected_ids": selected_ids,
           "temperature": 0.0, "max_new_tokens": args.max_new_tokens, "workers": args.workers,
           "timeout_s": args.timeout, "max_retries": 0, "provider_overrides": overrides,
           "json_mode": False, "latency_scope": "request_wall_time"}
    if args.transport == "responses":
        run.update(transport="responses", global_schema_constraints=True)
    output = args.output
    predictions = []
    if args.resume:
        previous = json.loads((output / "run.json").read_text("utf-8"))
        if any(previous.get(key) != value for key, value in run.items()):
            raise ValueError("Resume settings differ from the original run")
        predictions = read_jsonl(output / "predictions.jsonl")
        expected = {m["id"]: m["expected"] for _, m in pairs}
        if len({p["id"] for p in predictions}) != len(predictions) or any(expected.get(p["id"]) != p["expected"] for p in predictions):
            raise ValueError("Resume data differ or contain duplicate IDs")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Use a new output directory or --resume")
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "run.json", {**run, "started_utc": datetime.now(timezone.utc).isoformat()})
        if any(m["task"] in PARTNER_SCHEMAS for _, m in pairs):
            shutil.copyfile(partner_protocol.__file__, output / "partner_prompt_snapshot.py")
        if any(m["task"] in REASONING_SCHEMAS for _, m in pairs):
            shutil.copyfile(reasoning_protocol.__file__, output / "reasoning_prompt_snapshot.py")
    completed = {p["id"] for p in predictions}
    pending = [(row, m) for row, m in pairs if m["id"] not in completed]
    if args.max_new_examples:
        pending = pending[:args.max_new_examples]
    print(f"Model={model}, split={args.split}, completed={len(completed)}, pending={len(pending)}, workers={args.workers}", flush=True)
    with OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=base_url,
                timeout=args.timeout, max_retries=0) as client:
        with (output / "predictions.jsonl").open("a", encoding="utf-8") as handle:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(evaluate_one, client, model, row, m, args.max_new_tokens, overrides, args.input_condition, args.transport)
                           for row, m in pending]
                for future in as_completed(futures):
                    result = future.result()
                    predictions.append(result)
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    print(f"{len(predictions)}/{run['n']} {result['task']} api_ok={result['api']['ok']} correct={result['score']['correct']} {result['latency_s']:.2f}s", flush=True)
    metrics = write_results(output, predictions, run)
    print(json.dumps({"complete": metrics["complete"], "api_failures": metrics["api_failures"],
                      "overall": metrics["overall"], "usage": metrics["usage_totals"]}, indent=2), flush=True)
    if metrics["api_failures"] == len(predictions):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
