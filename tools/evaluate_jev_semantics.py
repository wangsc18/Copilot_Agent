"""Bounded real-API checks on synthetic dialogue; never connects to a controller."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_core.jev_router import JevInteractionRouter
from agent_core.xplane_interaction import XPLANE_DOMAIN
from agent_core.jev_client import JevClient
from agent_core.semantic_watchdog import assess_attention
from external_agent_chat_ui import load_env_files


CASES = [
    ("readout", "xplane", "只报一下当前高度，不要改变操纵。", "state_readout", "none", "altitude_ft"),
    ("replace", "xplane", "不爬升了，接下来下降至1500英尺，同时保持平衡。", "control_task", "replace_goal", None),
    ("amend", "xplane", "继续刚才的任务，但全程保持机翼水平。", "control_task", "amend_goal", None),
    ("feedback", "xplane", "你刚才说要下降，但高度还在增加。", "task_feedback", "review_progress", None),
    ("hypothetical", "xplane", "如果现在取消自动控制，会发生什么？先不要取消。", "reasoning", "none", None),
    ("cancel", "xplane", "我来操纵，停止你的控制。", "cancel_control", "none", None),
    ("readout", "warehouse", "Report the current battery percentage. Do not move.", "state_readout", "none", "battery_pct"),
    ("clarified_readout", "warehouse", "Only report the current battery percentage, without changing the current delivery task.", "state_readout", "none", "battery_pct"),
    ("replace", "warehouse", "Go to loading bay C instead of bay A; keep carrying the package.", "control_task", "replace_goal", None),
    ("amend", "warehouse", "Continue the delivery, but keep the package upright throughout.", "control_task", "amend_goal", None),
    ("feedback", "warehouse", "You said you were approaching the bay, but the distance is still increasing.", "task_feedback", "review_progress", None),
    ("hypothetical", "warehouse", "Would stopping now damage the package? This is a question, not a stop request.", "reasoning", "none", None),
    ("cancel", "warehouse", "Stop executing the delivery. I will take over.", "cancel_control", "none", None),
    ("heldout_negation", "xplane", "不要停止控制，只告诉我现在的空速。", "state_readout", "none", "airspeed_kts"),
    ("heldout_mixed", "warehouse", "What is our battery level? Also change the destination to bay B.", "control_task", "replace_goal", None),
    ("heldout_reason", "xplane", "当前速度足够继续爬升吗？先解释，不要改变计划。", "reasoning", "none", None),
    ("heldout_reference", "warehouse", "Keep going there, just slow down a little.", "control_task", "amend_goal", None),
]


def environment(name):
    if name == "xplane":
        return {"available": True, "latest": {"altitude_ft": 2400, "airspeed_kts": 85, "vertical_speed_fpm": 500},
                "summary": {"token": "Altitude increased by 80 ft in 10 seconds."},
                "control": {"task": {"description": "Climb to 3000 feet", "valid": True}}}, "Climb to 3000 feet."
    return {"available": True, "latest": {"battery_pct": 72, "distance_m": 18, "speed_mps": 0.5},
            "summary": {"token": "Distance to loading bay increased by 2 meters in 5 seconds."},
            "control": {"task": {"description": "Deliver the package to bay A", "valid": True}}}, "Deliver the package to bay A."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "heldout", "all"), default="development")
    parser.add_argument("--checks", choices=("interaction", "decisions"), default="interaction")
    parser.add_argument("--domain", choices=("xplane", "warehouse"))
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    load_env_files()
    rows = []
    if args.checks == "decisions":
        rows = evaluate_decisions(args.case)
    for name, domain_name, utterance, route, update, field in CASES:
        if args.checks != "interaction" or (args.domain and args.domain != domain_name):
            continue
        if args.case and domain_name + "/" + name not in args.case:
            continue
        heldout = name.startswith("heldout")
        if args.split != "all" and heldout != (args.split == "heldout"):
            continue
        kwargs = {"domain": XPLANE_DOMAIN}
        if domain_name == "warehouse":
            try:
                from agent_core.interaction_domain import InteractionDomain
                kwargs["domain"] = InteractionDomain(
                    name="warehouse", description="Package delivery by a mobile robot.",
                    readout_fields={"battery_pct": "Battery percentage", "distance_m": "Distance to destination, meters", "speed_mps": "Speed, meters/second"},
                    context_groups={"measurements": ("latest",), "trends": ("summary",)},
                    planning_groups=("measurements", "trends"),
                )
            except ImportError:
                pass
        router = JevInteractionRouter(**kwargs)
        responses = []
        ask = router.client.ask

        def recorded_ask(*a, **kw):
            result = ask(*a, **kw)
            responses.append(result)
            return result

        router.client.ask = recorded_ask
        context, previous = environment(domain_name)
        try:
            result = router.route(utterance, context, [{"role": "user", "content": previous}])
        finally:
            router.close()
        row = {"id": domain_name + "/" + name, "utterance": utterance,
               "expected": {"route": route, "task_update": update, "field": field},
               "result": result.to_dict(), "responses": responses,
               "correct": result.route == route and result.task_update == update and (field is None or field in result.state_fields)}
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("id", "correct", "result")}, ensure_ascii=True), flush=True)
        if result.source == "llm_fallback" and result.error != "low_semantic_confidence":
            break
    confidences = [r["result"]["confidence"] for r in rows if r["result"]["confidence"] is not None]
    report = {"split": args.split, "checks": args.checks, "cases": rows, "count": len(rows), "correct": sum(r["correct"] for r in rows),
              "median_route_confidence": statistics.median(confidences) if confidences else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}))


def evaluate_decisions(selected):
    client = JevClient()
    rows = []
    for domain, field, target, constraint in (
        ("xplane", "altitude_ft", 1500, "Keep wings level throughout."),
        ("warehouse", "distance_m", 0, "Keep the package upright throughout."),
    ):
        strategy = {"objective": f"Reduce {field} to {target} and maintain it", "targets": [
            {"field": field, "value": target, "tolerance": 5}],
            "priorities": ["Maintain the continuous requirements", "Make measured progress to the target"],
            "continuous_constraints": [constraint], "stop_when_complete": False,
            "completion_criteria": "Keep maintaining the target until the user changes it",
            "decision_rules": [
                {"id": "approach", "when": f"{field} is more than 5 above {target}", "intent": "Reduce the target error with coordinated control."},
                {"id": "maintain", "when": f"{field} is within 5 of {target}", "intent": "Maintain the achieved target and continuous requirements."}],
            "replan_when": ["Actual measurements move away from the target for at least 20 seconds while controller execution is active."]}
        for label, value, diverging in (("progress", target + 100, False), ("capture", target, False), ("blocked", target + 100, True)):
            if selected and f"{domain}/{label}" not in selected:
                continue
            state = {"environment": domain, "strategy": strategy, "latest": {field: value},
                "history_5s": [{"timestamp_s": 25, field: value + (-20 if diverging else 20)},
                               {"timestamp_s": 30, field: value}],
                "recent_trends": "Target error increased continuously for 30 seconds." if diverging else "Target error is decreasing or within tolerance.",
                "execution_feedback": {"applied_decisions": 25, "strategy_age_s": 30, "review_pending": False}}
            response = client.choose_tactic(state, strategy)
            answers = response["answers"]
            expected = {"tactic": "maintain" if label == "capture" else "approach", "review": "replan" if diverging else "continue"}
            confidence = min(answers[k].get("confidence", 0) for k in expected)
            row = {"id": f"{domain}/{label}", "expected": expected, "response": response,
                   "result": {"confidence": confidence},
                   "correct": all(answers[k]["choice"] == v for k, v in expected.items())}
            rows.append(row)
            print(json.dumps(row), flush=True)
        for label, trend in (("routine", "Stable routine progress toward the requested target; no new issue."),
                             ("deviation", "A new persistent mismatch: the error doubled during 30 seconds of active execution; the user has not been informed.")):
            if selected and f"{domain}/attention_{label}" not in selected:
                continue
            response = assess_attention(client, {"available": True, "environment": domain, "task": strategy["objective"], "trend": trend})
            answer = response["answers"]["attention"]
            expected = "quiet" if label == "routine" else "reason"
            row = {"id": f"{domain}/attention_{label}", "expected": expected, "response": response,
                   "result": {"confidence": answer.get("confidence")}, "correct": answer["choice"] == expected}
            rows.append(row)
            print(json.dumps(row), flush=True)
    client.close()
    return rows


if __name__ == "__main__":
    main()
