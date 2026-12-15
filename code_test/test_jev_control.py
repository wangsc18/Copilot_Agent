import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from agent_core.agent_tools import AgentToolBridge
from agent_core.control_authority import ControlRuntimeMode
from agent_core.jev_control import parse_jev_goal
from agent_core.jev_router import JevRoutingDecision
from code_test.fixtures import make_snapshot
from external_agent_chat_ui import ExternalAgentChatApp, _compact_control_planner_state_context


class JevControlSmokeTest(unittest.TestCase):
    def test_strategy_update_repairs_once_and_reports_retained_task(self):
        goal = {
            "schema_version": 2, "objective": "Descend to 1500 feet",
            "targets": [{"field": "altitude_ft", "value": 1500, "tolerance": 50}],
            "guidance": "Establish descent, then capture altitude.",
            "continuous_constraints": ["Maintain wings level throughout the task."],
            "priorities": ["Progress toward the pilot's target"],
            "decision_rules": [{"id": "descend", "when": "Above target", "intent": "Establish descent"}],
            "replan_when": ["Measured progress persistently contradicts the goal"],
            "completion_criteria": "Continue maintaining the target until updated",
            "review_after_s": 60, "stop_when_complete": False, "configuration_options": [],
        }
        invalid = {**goal, "decision_rules": [
            {"id": f"rule_{i}", "when": "Condition", "intent": "Intent"} for i in range(7)]}
        old = {"task": {"generation": 4, "description": "Climb to 3000 feet", "valid": True},
               "active_plan": {"plan_id": "old-plan", "objective": "Climb to 3000 feet"}, "mode": "active"}
        decision = JevRoutingDecision("control_task", task_update="replace_goal")
        for repaired in (True, False):
            with self.subTest(repaired=repaired):
                calls, submissions, logs = [], [], []
                results = iter([invalid, goal if repaired else invalid])
                reads = []

                def context():
                    reads.append(1)
                    return {"control": old, "latest": {"altitude_ft": 2400 + len(reads)}}

                def request(**kwargs):
                    calls.append(kwargs)
                    self.assertEqual(submissions, [])
                    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls",
                        message=SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(
                            name="execute_jev_goal", arguments=json.dumps(next(results))))]))])

                def submit(prompt, arguments, **kwargs):
                    submissions.append((prompt, parse_jev_goal(arguments).to_dict(), kwargs))
                    return {"ok": True, "mode": "active"}

                tools = SimpleNamespace(control_backend="jev_control", control_tool_name="execute_jev_goal",
                                        control_status=lambda: old, replace_control_task=submit)
                app = SimpleNamespace(tools=tools, model="mock",
                    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=request))),
                    _build_state_context=context, _model_request_overrides=lambda: {},
                    _log_terminal=logs.append, _current_voice_lang=lambda: "en",
                    _control_planner_timeout_s=8, _control_planner_max_tokens=1600)
                reply, _, events, _ = ExternalAgentChatApp._run_initial_control_planner(
                    app, "Descend to 1500 feet", interaction_decision=decision)
                self.assertEqual(len(calls), 2)
                self.assertEqual([c["max_tokens"] for c in calls], [1600, 1600])
                first = json.loads(calls[0]["messages"][1]["content"])
                second = json.loads(calls[1]["messages"][1]["content"])
                self.assertEqual(first["task_update"], "replace_goal")
                self.assertEqual(first["pilot_update"], "Descend to 1500 feet")
                self.assertIn("1-6", second["protocol_repair"]["validation_error"])
                self.assertEqual(second["protocol_repair"]["rejected_arguments"], invalid)
                self.assertNotEqual(first["state_context"]["latest"], second["state_context"]["latest"])
                self.assertTrue(any("[control_planner_validation_failed]" in line for line in logs))
                if repaired:
                    self.assertEqual(events, ["Tool execute_jev_goal: OK"])
                    self.assertEqual(len(submissions), 1)
                    self.assertEqual(submissions[0][2]["expected_current_generation"], 4)
                    self.assertEqual(submissions[0][1]["continuous_constraints"], goal["continuous_constraints"])
                else:
                    self.assertEqual(submissions, [])
                    self.assertEqual(events, ["Tool execute_jev_goal: FAILED"])
                    self.assertIn("not applied", reply)
                    self.assertIn("Climb to 3000 feet", reply)
                    self.assertTrue(any("[control_update_failed]" in line for line in logs))

    def test_strategy_tactic_control_write_replace_cancel(self):
        goal = {"schema_version": 2, "objective": "Climb and hold heading", "targets": [
            {"field": "altitude_ft", "value": 4500, "tolerance": 30}],
            "guidance": "Coordinate all axes and power; avoid overshoot.",
            "continuous_constraints": ["Maintain coordinated flight through every tactic."],
            "priorities": ["Preserve energy and attitude control", "Make altitude progress"],
            "decision_rules": [
                {"id": "climb", "when": "Below target with adequate energy; default while progressing.",
                 "intent": "Continue coordinated climb."},
                {"id": "recover_energy", "when": "Airspeed is low or falling rapidly.",
                 "intent": "Reduce climb demand and regain energy before climbing further."},
                {"id": "capture", "when": "Approaching target altitude.",
                 "intent": "Anticipate level off and maintain heading and speed."}],
            "replan_when": ["Unexpected failure or persistent lack of progress."],
            "completion_criteria": "Keep stabilizing until the pilot updates or cancels the task.",
            "review_after_s": 90, "stop_when_complete": False,
            "configuration_options": [{"parkbrake": 0}]}
        snapshot = make_snapshot(park_brake_ratio=1.0)
        writes = []
        events = []

        def write(plan):
            writes.append({a.type.value: a.value for a in plan.actions})
            return SimpleNamespace(success=True, executed=list(writes[-1]), error=None)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "TYPESAFE_API_KEY": "test-key", "JEV_TRACE_DIR": directory,
            "JEV_CONTROL_STEPS": "3,3,3,5", "JEV_MAX_STATE_AGE_S": "2.0",
        }):
            bridge = AgentToolBridge(monitor=SimpleNamespace(get_latest=lambda: snapshot),
                situation_engine=None, guard=None, executor=SimpleNamespace(execute_direct=write),
                control_backend="jev_control", control_mode=ControlRuntimeMode.ACTIVE)
            runtime = bridge.control_runtime
            runtime.add_event_listener(events.append)
            planner_calls = []
            request_stages = []

            def plan_request(**kwargs):
                planner_calls.append(kwargs)
                self.assertEqual(kwargs["tool_choice"]["function"]["name"], "execute_jev_goal")
                self.assertIn("Jev", kwargs["messages"][0]["content"])
                schema = kwargs["tools"][0]["function"]["parameters"]
                self.assertIn("decision_rules", schema["required"])
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls",
                    message=SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(
                        name="execute_jev_goal", arguments=json.dumps(goal)))]))])

            app = SimpleNamespace(tools=bridge, model="test-planner",
                client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=plan_request))),
                _build_state_context=lambda: {"control": bridge.control_status()},
                _model_request_overrides=lambda: {}, _log_terminal=lambda text: None,
                _current_voice_lang=lambda: "en")
            hook = [None]

            def decide(request):
                nonlocal snapshot
                self.assertEqual(request.url.path, "/v1/systemone")
                self.assertEqual(request.headers["Authorization"], "Bearer test-key")
                payload = json.loads(request.content)
                stage = next(iter(payload["questions"]))
                request_stages.append(stage)
                criteria = payload["questions"][stage]["criteria"]
                self.assertLessEqual(len(criteria), 255)
                self.assertEqual(payload["state"]["strategy"]["priorities"], goal["priorities"])
                self.assertEqual(payload["state"]["strategy"]["continuous_constraints"], goal["continuous_constraints"])
                if stage == "tactic":
                    choice = "recover_energy" if payload["state"]["latest"]["airspeed_kts"] < 75 else "climb"
                    self.assertEqual(criteria[choice]["intent"], goal["decision_rules"][choice == "recover_energy"]["intent"])
                    # The next control request must read the new observation, not reuse this one.
                    snapshot = replace(snapshot, timestamp_s=time.time(), pitch_deg=snapshot.pitch_deg + 1)
                    return httpx.Response(200, json={"answers": {
                        "tactic": {"choice": choice, "confidence": 0.9}, "review": {"choice": "continue"}}})
                tactic = payload["state"]["selected_tactic"]["id"]
                self.assertEqual(payload["state"]["latest"]["pitch_deg"], snapshot.pitch_deg)
                base = payload["state"]["base_vector"]
                pitch_delta = -3 if tactic == "recover_energy" else 3
                desired = [base[0] + pitch_delta, base[1] - 3, base[2] + 3, base[3] + 5, 0, 0, 1, 0]
                choice = next(key for key, value in criteria.items() if key != "replan" and json.loads(value) == desired)
                if hook[0] is not None:
                    callback, hook[0] = hook[0], None
                    callback()
                return httpx.Response(200, json={"model": "jev-test", "answers": {"control": {
                    "choice": choice, "confidence": 0.8, "probabilities": {choice: 1.0}}}})

            runtime.client._http.close()
            runtime.client._http = httpx.Client(transport=httpx.MockTransport(decide))
            try:
                reply, _, tool_events, _ = ExternalAgentChatApp._run_initial_control_planner(app, "Climb")
                self.assertIn("Jev", reply)
                self.assertEqual(tool_events, ["Tool execute_jev_goal: OK"])
                runtime._tick(time.monotonic())
                runtime._decide_once()
                runtime._tick(time.monotonic())
                runtime._tick(time.monotonic())
                self.assertEqual(writes[-1], writes[-2])
                self.assertEqual(writes[-1]["set_pitch_cmd"], 0.03)
                self.assertEqual(writes[-1]["set_roll_cmd"], -0.03)
                self.assertEqual(writes[-1]["set_throttle"], 0.55)
                self.assertEqual(writes[-1]["set_park_brake"], 0)
                self.assertEqual(runtime.status()["current_tactic"]["id"], "climb")
                initial_plan_id = runtime.status()["active_plan"]["plan_id"]
                snapshot = replace(snapshot, timestamp_s=time.time(), airspeed_kts=65)
                runtime._decide_once()
                runtime._tick(time.monotonic())
                self.assertEqual(runtime.status()["current_tactic"]["id"], "recover_energy")
                self.assertEqual(runtime.status()["active_plan"]["plan_id"], initial_plan_id)
                self.assertEqual(writes[-1]["set_pitch_cmd"], 0.0)
                self.assertEqual(writes[-1]["set_throttle"], 0.6)
                self.assertEqual(len(planner_calls), 1)
                self.assertEqual(request_stages, ["tactic", "control", "tactic", "control"])
                progress = _compact_control_planner_state_context({"control": bridge.control_status()})["jev_progress"]
                self.assertEqual(progress["current_tactic"]["id"], "recover_energy")
                self.assertEqual(set(progress["last_decision"]["stage_latency_ms"]), {"tactic", "control"})
                accepted_vector = runtime._last_vector

                def replace_goal():
                    replacement = parse_jev_goal({**goal, "objective": "Updated task"})
                    result = runtime.authorize_and_submit("Updated task", replacement,
                        expected_current_generation=runtime.current_task().generation)
                    self.assertTrue(result["ok"])

                hook[0] = replace_goal
                runtime._decide_once()
                self.assertEqual(runtime._last_vector, accepted_vector)
                self.assertEqual(events[-1].reason, "task_changed")
                hook[0] = lambda: runtime.request_cancel("test")
                runtime._decide_once()
                self.assertIsNone(runtime.status()["active_plan"])
                self.assertIsNone(runtime._last_vector)
                records = [json.loads(x) for x in Path(runtime.trace_path).read_text(encoding="utf-8").splitlines()]
                self.assertTrue(any(x["event"] == "strategy" for x in records))
                self.assertTrue(any(x["event"] == "applied" for x in records))
                self.assertTrue(any(x["event"] == "discarded" for x in records))
                self.assertNotIn("test-key", Path(runtime.trace_path).read_text(encoding="utf-8"))
            finally:
                runtime.stop()

    def test_full_throttle_executes_even_when_review_is_requested(self):
        goal = parse_jev_goal({"schema_version": 2, "objective": "Accelerate along the runway at full throttle",
            "targets": [{"field": "airspeed_kts", "value": 55, "tolerance": 3}],
            "guidance": "Maintain direction and accelerate.", "priorities": ["Directional control", "Acceleration"],
            "decision_rules": [{"id": "takeoff_roll", "when": "On ground below 55 kt", "intent": "Use full throttle and track heading."}],
            "replan_when": ["No acceleration despite applied full throttle"], "completion_criteria": "Continue stabilization",
            "review_after_s": 60, "stop_when_complete": False,
            "configuration_options": [{"set_flaps": 0}, {"set_flaps": 10}]})
        # Initial observation from the reported run, including its unusual raw IAS.
        snapshot = make_snapshot(throttle_cmd=0.0, airspeed_kts=-21, ground_speed_kts=0.0004,
                                 on_ground_any=1, roll_control_ratio=-0.01)
        writes, events, feedback = [], [], []

        def write(plan):
            writes.append({a.type.value: a.value for a in plan.actions})
            return SimpleNamespace(success=True, executed=list(writes[-1]), error=None)

        def reply(request):
            payload = json.loads(request.content)
            if "tactic" in payload["questions"]:
                self.assertNotIn("replan", payload["questions"]["tactic"]["criteria"])
                feedback.append(payload["state"]["execution_feedback"])
                return httpx.Response(200, json={"answers": {
                    "tactic": {"choice": "takeoff_roll", "confidence": 0.34},
                    "review": {"choice": "replan", "confidence": 0.25}}})
            criteria = payload["questions"]["control"]["criteria"]
            self.assertNotIn("replan", criteria)
            self.assertLessEqual(len(criteria), 255)
            self.assertEqual(json.loads(criteria["full_throttle_config_0"]), [0, -1, 0, 100, 0, 0, 1, 0])
            return httpx.Response(200, json={"answers": {"control": {"choice": "full_throttle_config_0", "confidence": 0.8}}})

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "TYPESAFE_API_KEY": "test-key", "JEV_TRACE_DIR": directory, "JEV_CONTROL_STEPS": "3,3,3,5",
        }):
            bridge = AgentToolBridge(monitor=SimpleNamespace(get_latest=lambda: snapshot), situation_engine=None,
                guard=None, executor=SimpleNamespace(execute_direct=write), control_backend="jev_control",
                control_mode=ControlRuntimeMode.ACTIVE)
            runtime = bridge.control_runtime
            runtime.add_event_listener(events.append)
            runtime.client._http.close()
            runtime.client._http = httpx.Client(transport=httpx.MockTransport(reply))
            try:
                self.assertTrue(runtime.authorize_and_submit("Full throttle", goal, expected_current_generation=None)["ok"])
                runtime._decide_once()
                runtime._tick(time.monotonic())
                self.assertEqual(writes[-1]["set_throttle"], 1.0)
                self.assertEqual(writes[-1]["set_roll_cmd"], -0.01)
                runtime._decide_once()
                runtime._tick(time.monotonic())
                self.assertEqual(writes[-1]["set_throttle"], 1.0)
                self.assertEqual(feedback[0]["applied_decisions"], 0)
                self.assertEqual(feedback[1]["applied_decisions"], 1)
                self.assertEqual(sum(e.reason == "jev_requested_replan" for e in events), 1)
                self.assertTrue(any(e.reason == "jev_control_written" for e in events))
            finally:
                runtime.stop()


if __name__ == "__main__":
    unittest.main()
