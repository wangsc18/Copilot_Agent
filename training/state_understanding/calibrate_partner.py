"""Fixed training-only prompt panels and label-independent output diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics

from common import load_data, read_jsonl, save_json
from partner_protocol import SCHEMAS, STATE_TOLERANCES


def direction(delta, tolerance):
    return "increase" if delta > tolerance else "decrease" if delta < -tolerance else "small_net_change"


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def prepare(args):
    if args.output.exists():
        raise ValueError("Use a new panel directory")
    rows, meta = load_data(args.data)
    candidates = []
    for row, m in zip(rows["train"], meta["train"]):
        if m["task"] not in SCHEMAS:
            continue
        context = json.loads(row["prompt"][-1]["content"])
        control_count = sum(s.get("first_change_at_s") is not None
                            for s in context["control_evidence"]["signals"].values())
        dynamic = any(s.get("quality") == "valid" and abs(s.get("delta", 0)) > STATE_TOLERANCES[field]
                      for field, s in context["state_evidence"]["signals"].items() if field in STATE_TOLERANCES)
        ias = context["state_evidence"]["signals"].get("airspeed_kts", {})
        has_ias = ias.get("quality") == "valid" and number(ias.get("current"))
        on_ground = context.get("current_auxiliary_readings", {}).get("on_ground")
        air = on_ground == 0 or (on_ground is None and (
            has_ias and ias["current"] > 40 or abs(context["state_evidence"]["signals"].get("altitude_ft", {}).get("delta", 0)) > 20))
        if m["task"] == "partner_action":
            stratum = "idle" if not control_count else "single" if control_count == 1 else "multi"
        elif m["task"] == "partner_response":
            stratum = f"controls_{bool(control_count)}_states_{dynamic}"
        else:
            stratum = ("air_" if air else "ground_") + ("dynamic" if dynamic else "steady")
        candidates.append({"id": m["id"], "session_id": m["session_id"], "task": m["task"],
                           "horizon_s": m["horizon_s"], "stratum": stratum, "has_ias": has_ias})
    sessions = sorted({m["session_id"] for m in candidates})
    rng = random.Random(42)
    rng.shuffle(sessions)
    half = (len(sessions) + 1) // 2
    panel_sessions = {"tune": set(sessions[:half]), "confirm": set(sessions[half:])}
    quotas = [("partner_action", 0, s, 4) for s in ("idle", "single", "multi")]
    quotas += [("partner_response", 0, f"controls_{c}_states_{s}", 3) for c in (False, True) for s in (False, True)]
    quotas += [("partner_forecast", h, s, 2) for h in (1, 3, 5)
               for s in ("air_dynamic", "air_steady", "ground_dynamic", "ground_steady")]
    result = {"source_split": "train", "seed": 42, "selection_uses_future_labels": False,
              "criteria": {"api_success_and_no_truncation": "100%", "valid_format": "100%",
                           "namespace_errors": 0, "internal_direction_and_arithmetic": ">=95% of reported items",
                           "forecast": "report channel/horizon MAE against persistence and linear extrapolation; do not require perfect future prediction"},
              "panels": {}}
    for name, allowed in panel_sessions.items():
        pool = [m for m in candidates if m["session_id"] in allowed]
        rng.shuffle(pool)
        selected, used, per_session = [], set(), Counter()
        for task, horizon, stratum, count in quotas:
            for _ in range(count):
                matching = [m for m in pool if m["id"] not in used and m["task"] == task
                            and m["horizon_s"] == horizon and m["stratum"] == stratum]
                if not matching:
                    matching = [m for m in pool if m["id"] not in used and m["task"] == task and m["horizon_s"] == horizon]
                if not matching:
                    raise ValueError(f"Insufficient training candidates: {name}/{task}/{horizon}")
                chosen = min(matching, key=lambda m: (not m["has_ias"] if task == "partner_forecast" else False,
                                                       per_session[m["session_id"]]))
                selected.append(chosen)
                used.add(chosen["id"])
                per_session[chosen["session_id"]] += 1
        result["panels"][name] = {"n": len(selected), "sessions": sorted(per_session), "items": selected}
    args.output.mkdir(parents=True)
    for name, panel in result["panels"].items():
        save_json(args.output / (name + "_ids.json"), [m["id"] for m in panel["items"]])
    save_json(args.output / "selection.json", result)
    print(json.dumps({name: {"n": p["n"], "sessions": len(p["sessions"]),
                            "forecast_with_ias": sum(m["task"] == "partner_forecast" and m["has_ias"] for m in p["items"]),
                            "forecast_strata": dict(Counter(m["stratum"] for m in p["items"] if m["task"] == "partner_forecast"))}
                      for name, p in result["panels"].items()}, indent=2))


def report(args):
    rows, meta = load_data(args.data)
    run = json.loads((args.results / "run.json").read_text("utf-8"))
    sources = {m["id"]: (row, m) for row, m in zip(rows[run["split"]], meta[run["split"]])}
    ps = read_jsonl(args.results / "predictions.jsonl")
    counts, action, forecast = Counter(), Counter(), defaultdict(list)
    for p in ps:
        if p["task"] not in SCHEMAS:
            continue
        context = json.loads(sources[p["id"]][0]["prompt"][-1]["content"])
        counts["examples"] += 1
        counts["format_valid"] += p["score"]["format_valid"]
        counts["api_ok"] += p["api"]["ok"]
        counts["truncated"] += p["score"]["truncated"]
        try:
            facts = json.loads(p["raw_response"])["facts"]
        except (ValueError, KeyError, TypeError):
            counts["unparseable"] += 1
            continue
        fields = context["control_evidence"]["fields"]
        if p["task"] == "partner_action":
            e = {v["control"] for v in p["expected"]["facts"]["changed_controls"]}
            a = {v["control"] for v in facts.get("changed_controls", [])}
            action.update(tp=len(e & a), fp=len(a - e), fn=len(e - a))
        if p["task"] in {"partner_action", "partner_response"}:
            for value in facts.get("changed_controls", []):
                name = value if isinstance(value, str) else value["control"]
                if name not in fields or fields[name]["kind"] == "command_phase":
                    counts["namespace_errors"] += 1
                    continue
                if isinstance(value, dict):
                    counts["direction_items"] += 1
                    counts["direction_consistent"] += value["net_direction"] == direction(value["delta"], fields[name]["tolerance"])
            for value in facts.get("command_activity", []):
                if value["control"] not in fields or fields[value["control"]]["kind"] != "command_phase":
                    counts["namespace_errors"] += 1
            counts["namespace_errors"] += sum(v not in fields for v in facts.get("unavailable_controls", []))
        states = facts.get("states", []) if p["task"] == "partner_forecast" else facts.get("state_changes", [])
        for s in states:
            field = s.get("field")
            if field not in STATE_TOLERANCES or not number(s.get("delta")):
                counts["namespace_errors"] += 1
                continue
            tol = STATE_TOLERANCES[field]
            counts["direction_items"] += 1
            counts["direction_consistent"] += s.get("net_direction") == direction(s["delta"], tol)
            current = context["state_evidence"]["signals"][field]["current"]
            if p["task"] == "partner_forecast":
                computed = s["value"] - current
            else:
                computed = s["current"] - s["start"]
            counts["arithmetic_items"] += 1
            counts["arithmetic_consistent"] += abs(s["delta"] - computed) <= max(.01, .02 * tol)
        if p["task"] == "partner_forecast":
            actual = {s["field"]: s for s in states}
            h = p["expected"]["facts"]["horizon_s"]
            evidence = context["state_evidence"]
            for truth in p["expected"]["facts"]["states"]:
                field = truth["field"]
                predicted = actual.get(field, {})
                signal = evidence["signals"][field]
                linear = signal["current"] + signal["delta"] / evidence["coverage_s"] * h
                forecast[(h, field, truth["unit"])].append({
                    "error": abs(predicted["value"] - truth["value"]) if number(predicted.get("value")) else None,
                    "persistence": abs(signal["current"] - truth["value"]), "linear": abs(linear - truth["value"])})
    measures = {}
    for (h, field, unit), values in sorted(forecast.items()):
        valid = [v["error"] for v in values if v["error"] is not None]
        measures[f"{h:g}s.{field}"] = {"n": len(values), "coverage": len(valid) / len(values), "unit": unit,
            "mae": statistics.mean(valid) if valid else None,
            "persistence_mae": statistics.mean(v["persistence"] for v in values),
            "linear_mae": statistics.mean(v["linear"] for v in values)}
    metrics = json.loads((args.results / "metrics.json").read_text("utf-8"))
    result = {"run": run, "counts": dict(counts), "action_channels": dict(action),
              "task_scores": metrics["by_group"]["task"], "forecast": measures,
              "direction_consistency": counts["direction_consistent"] / counts["direction_items"] if counts["direction_items"] else None,
              "arithmetic_consistency": counts["arithmetic_consistent"] / counts["arithmetic_items"] if counts["arithmetic_items"] else None,
              "postprocessing_applied": False}
    if action["tp"]:
        result["action_precision"] = action["tp"] / (action["tp"] + action["fp"])
        result["action_recall"] = action["tp"] / (action["tp"] + action["fn"])
    save_json(args.results / "quality.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"run", "task_scores", "forecast"}}, indent=2))
    print(json.dumps({t:{"n":v["n"],"facts":v["facts_correct_rate"]} for t,v in result["task_scores"].items()}, indent=2))
    print(json.dumps(measures, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "report"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.command == "prepare" and not args.output or args.command == "report" and not args.results:
        parser.error("prepare requires --output; report requires --results")
    {"prepare":prepare, "report":report}[args.command](args)


if __name__ == "__main__":
    main()
