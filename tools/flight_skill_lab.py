"""Offline authoring and one manually initialized, real X-Plane trial at a time."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_core.flight_skills import SKILL_PLANNER_PROMPT, condition_matches, parse_policy, skill_tool_schema


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_case(case):
    parse_policy(case["policy"])
    if case.get("case_version") != 1 or case.get("status") not in {"candidate", "field_validated"}:
        raise ValueError("case_version=1 and explicit candidate/field_validated status required")
    acceptance = case["acceptance"]
    stages = {s["id"] for s in case["policy"]["stages"]}
    if acceptance["terminal_stage"] not in stages:
        raise ValueError("acceptance terminal stage must exist")
    if not 1 <= acceptance["window_s"] <= case["duration_s"] or not 0 < acceptance["minimum_fraction"] <= 1:
        raise ValueError("invalid observation window or acceptance fraction")
    if not acceptance["targets"]:
        raise ValueError("acceptance requires measured targets")
    for item in acceptance["targets"]:
        if (not isinstance(item.get("field"), str) or not math.isfinite(item["value"])
                or not math.isfinite(item["tolerance"]) or item["tolerance"] <= 0):
            raise ValueError("invalid acceptance target")
    return case


def generate(args):
    from openai import OpenAI
    case = read_json(args.case)
    model = os.getenv("OPENAI_MODEL", "deepseek-v4-flash")
    extra = {"extra_body": {"thinking": {"type": "disabled"}}} if "deepseek" in model.lower() else {}
    with OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL") or None) as client:
        response = client.chat.completions.create(
            model=model, messages=[{"role": "system", "content": SKILL_PLANNER_PROMPT},
                                   {"role": "user", "content": json.dumps(case, ensure_ascii=False)}],
            tools=[skill_tool_schema()], tool_choice={"type": "function", "function": {"name": "execute_jev_goal"}},
            temperature=0, max_tokens=3000, timeout=60, **extra)
    message = response.choices[0].message
    if response.choices[0].finish_reason == "length" or not message.tool_calls:
        raise ValueError("generation incomplete; no candidate written")
    case["policy"] = parse_policy(json.loads(message.tool_calls[0].function.arguments))
    case["status"] = "candidate"
    case["generation"] = {"model": model, "timestamp_s": time.time()}
    check_case(case)
    write_json(args.output, case)
    print(f"Candidate written: {args.output}. Flight validation pending.")


def build_report(directory):
    directory = Path(directory)
    case, metadata = read_json(directory / "case.json"), read_json(directory / "run.json")
    records = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rule = case["acceptance"]
    end = max((r["elapsed_sim_s"] for r in records), default=0)
    tail = [r for r in records if r["elapsed_sim_s"] >= end - rule["window_s"]]
    coverage = bool(tail) and tail[-1]["elapsed_sim_s"] - tail[0]["elapsed_sim_s"] >= rule["window_s"] - 0.5
    metrics = {}
    for target in rule["targets"]:
        errors = []
        for row in tail:
            value = row["state"].get(target["field"])
            if isinstance(value, (int, float)) and math.isfinite(value):
                error = value - target["value"]
                if "heading" in target["field"]:
                    error = (error + 180) % 360 - 180
                errors.append(abs(error))
        fraction = sum(e <= target["tolerance"] for e in errors) / len(tail) if tail else 0
        metrics[target["field"]] = {"mae": sum(errors) / len(errors) if errors else None,
            "max_error": max(errors) if errors else None, "available_samples": len(errors),
            "within_tolerance_fraction": fraction, "tolerance": target["tolerance"],
            "passed": coverage and fraction >= rule["minimum_fraction"]}
    stage_ok = bool(tail) and all(r["stage"] == rule["terminal_stage"] for r in tail)
    ap_ok = bool(tail) and all(not r.get("handoff_pending", False) and
                             (r["confirmed"] or r["manual"]) for r in tail)
    errors = metadata.get("errors", [])
    passed = (metadata.get("completed") is True and coverage and stage_ok and ap_ok
              and not errors and all(m["passed"] for m in metrics.values()))
    result = {"status": "field_trial_passed" if passed else "field_trial_not_passed", "passed": passed,
              "selector": metadata["selector"], "sample_count": len(records), "observed_sim_s": end,
              "window_s": rule["window_s"], "coverage_ok": coverage, "terminal_stage_ok": stage_ok,
              "controller_confirmed": ap_ok, "metrics": metrics, "errors": errors,
              "handoff_pending_samples": sum(bool(r.get("handoff_pending")) for r in records),
              "trace_path": metadata["trace_path"], "review_requests": metadata.get("review_requests", [])}
    write_json(directory / "report.json", result)
    return result


def run(args):
    from agent_core.copilot_state_monitor import FlightStateMonitor
    from agent_core.copilot_guard_executor import ActionExecutor
    from agent_core.control_authority import ControlRuntimeMode
    from agent_core.flight_skill_runtime import FlightSkillRuntime
    from agent_core.jev_control import parse_jev_goal
    from agent_core.live_state_summary import LiveStateSummary
    from agent_core.xplane_autopilot import XPlaneAutopilot

    case = check_case(copy.deepcopy(read_json(args.case)))
    directory = Path(args.output)
    if (directory / "run.json").exists():
        raise ValueError("Use a new output directory for each trial")
    monitor = FlightStateMonitor.from_env(xp_host=args.host, xp_port=args.port)
    executor = ActionExecutor.from_axis_config(xp_host=args.host, xp_port=args.port, config_path=ROOT / "control_axis_config.json")
    metadata = {"selector": args.selector, "completed": False, "errors": [], "review_requests": []}

    def event(value):
        record = value.to_dict() if hasattr(value, "to_dict") else vars(value)
        if record.get("status") == "failed":
            metadata["errors"].append(record)
        if record.get("status") == "replan_required":
            metadata["review_requests"].append(record)

    def write_action(plan):
        result = executor.execute_direct(plan)
        return {"ok": result.success, "executed": result.executed, "error": result.error}

    runtime = FlightSkillRuntime(read_state=monitor.get_latest, read_summary=LiveStateSummary(monitor).read,
        write_action=write_action, mode=ControlRuntimeMode.ACTIVE, decision_source=args.selector, on_event=event,
        autopilot=XPlaneAutopilot(xp_host=args.host, xp_port=args.port), trace_dir=directory)
    metadata["trace_path"] = str(runtime.trace_path)
    monitor.start()
    try:
        deadline = time.monotonic() + 5
        while monitor.get_latest() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        snapshot = monitor.get_latest()
        if snapshot is None:
            raise RuntimeError("No X-Plane state. Load the scene and check XPlaneConnect.")
        if not all(condition_matches(c, snapshot) for c in case.get("initial_conditions", [])):
            raise ValueError("Loaded scene does not match initial_conditions")
        if args.heading is not None:
            heading = snapshot.heading_magnetic_deg if args.heading == "current" else float(args.heading)
            for stage in case["policy"]["stages"]:
                for skill in stage["skills"]:
                    if "heading_deg" in skill["params"]:
                        skill["params"]["heading_deg"] = heading
        if args.altitude is not None:
            for stage in case["policy"]["stages"]:
                for skill in stage["skills"]:
                    if skill["skill"] == "altitude_capture":
                        skill["params"]["altitude_ft"] = args.altitude
            for target in case["acceptance"]["targets"]:
                if target["field"] == "altitude_ft":
                    target["value"] = args.altitude
        write_json(directory / "case.json", case)
        result = runtime.authorize_and_submit(case["policy"]["objective"], parse_jev_goal(case["policy"]), expected_current_generation=None)
        if not result["ok"]:
            raise RuntimeError(json.dumps(result))
        runtime.start()
        print("Controlling the loaded X-Plane scene. Ctrl+C cancels and releases control.", flush=True)
        duration_s = args.seconds or case["duration_s"]
        first_sim = None
        last_timestamp = None
        with (directory / "samples.jsonl").open("w", encoding="utf-8") as stream:
            while True:
                state, status = monitor.get_latest(), runtime.status()
                if status.get("active_plan") is None:
                    raise RuntimeError("Controller stopped before the trial ended")
                if state is not None and state.timestamp_s != last_timestamp and not state.sim_paused:
                    last_timestamp = state.timestamp_s
                    clock = state.flight_time_s if state.flight_time_s is not None else state.timestamp_s
                    if first_sim is None:
                        first_sim = clock
                    record = {"elapsed_sim_s": clock - first_sim, "state": runtime._state_values(state),
                              "stage": status["skill_stage"], "confirmed": status["command_confirmed"],
                              "manual": runtime._manual_control, "handoff_pending": status["handoff_pending"]}
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    if record["elapsed_sim_s"] >= duration_s:
                        break
                time.sleep(0.2)
        metadata["completed"] = True
    except KeyboardInterrupt:
        metadata["errors"].append("operator_cancelled")
    except Exception as exc:
        metadata["errors"].append(str(exc))
        raise
    finally:
        runtime.stop()
        monitor.stop()
        executor.close()
        write_json(directory / "run.json", metadata)
    result = build_report(directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Control released. Report: {directory / 'report.json'}")


def export(args):
    reviews = read_json(args.reviews) if args.reviews else {}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as stream:
        for index, line in enumerate(Path(args.trace).read_text(encoding="utf-8").splitlines()):
            record = json.loads(line)
            if record.get("event") != "skill_decision" or record.get("discarded"):
                continue
            review = reviews.get(str(index))
            label = review.get("choice") if isinstance(review, dict) else None
            if label is not None and label not in record["candidates"]:
                raise ValueError(f"Review {index} labels a non-candidate choice")
            sample = {"record_id": index, "input": record["input"], "candidates": record["candidates"],
                      "model_output": record["response"]["answers"]["flight_skill"],
                      "target": label, "label_source": "human_review" if label else "unreviewed",
                      "eligible_for_supervised_training": label is not None,
                      "review": review, "source_trace": str(args.trace), "plan_id": record["plan_id"]}
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1
    print(f"Exported {count} causal decision samples; unreviewed predictions are NOT ground truth.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "generate", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("case")
        if name != "check":
            sub.add_argument("--output", required=True)
        if name == "run":
            sub.add_argument("--selector", choices=["reference", "jev"], default="reference")
            sub.add_argument("--seconds", type=float, help="Trial duration in simulator seconds; pauses do not count")
            sub.add_argument("--heading", help="current, or a numeric magnetic heading")
            sub.add_argument("--altitude", type=float, help="Override final MSL altitude and its acceptance target")
            sub.add_argument("--host", default="127.0.0.1")
            sub.add_argument("--port", default=49009, type=int)
    commands.add_parser("report").add_argument("directory")
    sub = commands.add_parser("export")
    sub.add_argument("trace")
    sub.add_argument("--reviews", help='JSON object keyed by record_id: {"42":{"choice":"continue","note":"..."}}')
    sub.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command in {"run", "generate"}:
        from external_agent_chat_ui import load_env_files
        load_env_files()
    if args.command == "check":
        check_case(read_json(args.case))
        print("Format and composition: PASSED. Aircraft capability and flight behavior: NOT evaluated.")
    elif args.command == "report":
        print(json.dumps(build_report(args.directory), ensure_ascii=False, indent=2))
    else:
        {"generate": generate, "run": run, "export": export}[args.command](args)


if __name__ == "__main__":
    main()
