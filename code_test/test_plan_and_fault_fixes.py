"""Focused offline reproductions; no live API calls or simulator writes."""
import copy
import json
import queue
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_core.flight_skills import bind_request_targets
from agent_core.jev_router import JevInteractionRouter
from agent_core.semantic_watchdog import SemanticWatchdog
from agent_core.xplane_interaction import XPLANE_DOMAIN
from code_test import test_flight_task_semantics as fixtures
from external_agent_chat_ui import ExternalAgentChatApp
from tools.xplane_fault_console import FAILURES, OBSERVATIONS, FaultConsole


class PlanFixTest(unittest.TestCase):
    setUp = fixtures.TaskSemanticsTest.setUp
    install = fixtures.TaskSemanticsTest.install
    tick = fixtures.TaskSemanticsTest.tick
    app = fixtures.TaskSemanticsTest.app

    def test_fractional_heading_and_cancel_flap_retraction(self):
        skill, stage, policy = fixtures.skill, fixtures.stage, fixtures.policy
        self.state = replace(self.state, heading_magnetic_deg=129.00868225097656, actual_flap_ratio=0.33)
        active = policy([
            stage("hold", fixtures.bundle(heading=129) + [skill("set_flaps", ratio=0.33)],
                  [fixtures.hold_transition("set_flaps", "retract")]),
            stage("retract", fixtures.bundle(heading=129) + [skill("set_flaps", ratio=0)]),
        ])
        self.install(active)
        self.tick()
        app = self.app()
        request = app._new_user_request("Turn right 30 degrees")
        raw = policy([stage("edit", [skill("heading_hold", heading_deg=159)])], update="amend",
            user_targets=[{"stage_id": "edit", "skill": "heading_hold", "param": "heading_deg",
                "value": 159, "basis": "actual_heading", "delta_deg": 30, "source_text": request["user_text"]}])
        app.client.chat.completions.create.return_value = fixtures.response(raw, tool=True)
        self.state = replace(self.state, heading_magnetic_deg=140)
        app._run_initial_control_planner(request["user_text"], request_id=request["request_id"])
        actual = self.runtime._stage()["skills"][0]["params"]["heading_deg"]
        self.assertAlmostEqual(actual, 159.00868225097656)
        self.assertEqual(app.client.chat.completions.create.call_count, 1)
        self.assertEqual(raw["user_targets"][0]["value"], 159)

        cancel = app._new_user_request("Cancel automatic retraction, keep the previous flap setting and altitude")
        self.assertEqual(cancel["previous_targets"]["set_flaps"]["ratio"], 0.33)
        raw = policy([stage("hold", fixtures.bundle(heading=actual) + [skill("set_flaps", ratio=0.3)])],
            user_targets=[{"stage_id": "hold", "skill": "set_flaps", "param": "ratio", "value": 0.3,
                           "basis": "previous_target", "source_text": "keep previous flap setting"},
                          {"stage_id": "hold", "skill": "altitude_capture", "param": "altitude_ft", "value": 1500,
                           "basis": "previous_target", "source_text": "keep altitude"}])
        app.client.chat.completions.create.return_value = fixtures.response(raw, tool=True)
        app._run_initial_control_planner(cancel["user_text"], request_id=cancel["request_id"])
        current = self.runtime._stage()
        self.assertEqual(current["transitions"], [])
        self.assertEqual(next(s for s in current["skills"] if s["skill"] == "set_flaps")["params"]["ratio"], 0.33)
        self.assertEqual(self.runtime._active.to_dict()["user_targets"][0]["value"], 0.33)
        self.assertEqual(app.client.chat.completions.create.call_count, 2)
        with self.assertRaisesRegex(ValueError, "frozen reference"):
            bind_request_targets(raw, {"request_id": "missing", "previous_targets": {}})

    def test_plan_question_goes_to_llm_with_active_graph_without_controls(self):
        self.install(fixtures.policy([
            fixtures.stage("hold", fixtures.bundle(), [fixtures.hold_transition("altitude_capture", "descend")]),
            fixtures.stage("descend", fixtures.bundle(1200))]))
        app = self.app()
        def ask(state, questions):
            self.assertIn("CURRENT PLAN", questions["route"]["instructions"])
            self.assertIn("remaining steps", questions["route"]["criteria"]["reasoning"])
            return {"answers": {k: {"choice": "reasoning" if k == "route" else "none" if k == "task_update" else "omit",
                                     "confidence": 0.98} for k in questions}}
        app.jev_router = JevInteractionRouter(client=SimpleNamespace(ask=ask), domain=XPLANE_DOMAIN)
        app._build_strategy_context = lambda: {}
        app._build_sop_prompt_section = lambda: ""
        app.client.chat.completions.create.return_value = fixtures.response({
            "reply": "Hold 1500 ft for ten stable seconds, then descend to 1200 ft.", "overlay": "Current plan"})
        active = self.runtime._active
        app._run_fast_then_slow_turn("Report our current plan", source="chat")
        app.client.chat.completions.create.assert_called_once()
        call = app.client.chat.completions.create.call_args.kwargs
        self.assertNotIn("tools", call)
        context = next(m["content"] for m in call["messages"] if m["content"].startswith("state_context="))
        control = json.loads(context.split("=", 1)[1])["control"]
        self.assertEqual(control["active_plan"]["stages"][0]["transitions"][0]["stable_for_s"], 10)
        self.assertIs(self.runtime._active, active)

    def test_alert_delivery_is_acknowledged_and_busy_turn_can_retry(self):
        for busy in (False, True):
            with self.subTest(busy=busy):
                app = self.app()
                app._stop_background = threading.Event()
                event = SimpleNamespace(semantic_context={"timestamp_s": self.wall, "context": {
                    "latest": {"aircraft_systems": {"engines": {"running": [0]}}}}})
                def get_event(timeout):
                    app._stop_background.set()  # Run one worker iteration only.
                    return event
                app.proactive_events = SimpleNamespace(get=get_event, task_done=Mock())
                app.proactive_watchdog = SimpleNamespace(complete_notification=Mock())
                app._voice_ptt_pressed = busy
                app._append_chat = Mock()
                call = fixtures.response({"message": "Engine power is lost; prioritize a controlled glide.",
                                          "topic": "engine_power", "change": "new",
                                          "urgency": "warning", "goal_checks": [],
                                          "evidence": "Engine running indication is off."}, tool=True)
                call.choices[0].finish_reason = "tool_calls"
                call.choices[0].message.tool_calls[0].function.name = "speak_to_user"
                app.client.chat.completions.create.return_value = call
                with patch.object(ExternalAgentChatApp, "_speak_proactive_result") as speak:
                    app._run_proactive_worker()
                ack = app.proactive_watchdog.complete_notification.call_args.kwargs
                self.assertEqual(ack["notified"], not busy)
                self.assertEqual(app.client.chat.completions.create.call_count, 0 if busy else 1)
                self.assertEqual(speak.call_count, 0 if busy else 1)
                if not busy:
                    prompt = app.client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
                    self.assertIn("one immediate recommended", prompt)
                    self.assertIn("No control changes", prompt)


class FaultMonitoringTest(unittest.TestCase):
    def test_attention_uses_observations_and_retries_undelivered_alert(self):
        events = []
        context = {"available": True, "latest": {"timestamp_s": 1,
                    "aircraft_systems": {"engines": {"running": [1]}}}}
        client = SimpleNamespace(ask=Mock(side_effect=[
            {"answers": {"attention": {"choice": "quiet", "confidence": 0.99}}},
            {"answers": {"attention": {"choice": "reason", "confidence": 0.95}}},
            {"answers": {"attention": {"choice": "reason", "confidence": 0.95}}},
        ]))
        watchdog = SemanticWatchdog(read_context=lambda: copy.deepcopy(context), on_event=events.append,
                                    log=Mock(), client=client, cooldown_s=0)
        watchdog.tick()
        context["latest"]["aircraft_systems"]["engines"]["running"] = [0]
        watchdog.tick()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["previous_observation"]["latest"]["aircraft_systems"]["engines"]["running"], [1])
        watchdog.tick()
        self.assertEqual(client.ask.call_count, 2)
        self.assertIsNone(watchdog._previous)
        watchdog.complete_notification(events[0], notified=False)
        watchdog.tick()
        self.assertEqual(len(events), 2)
        watchdog.complete_notification(events[1], notified=True)
        self.assertEqual(watchdog._previous["latest"]["aircraft_systems"]["engines"]["running"], [0])
        self.assertNotIn("failures", client.ask.call_args.args[0])

    def test_injection_readback_log_and_restore_only_touched_failure(self):
        values = {ref: [0.] for ref in [*FAILURES.values(), *OBSERVATIONS.values()]}
        values[FAILURES["generator_failure"]] = [3.]
        writes = []
        class Client:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def getDREFs(self, refs):
                return [values[ref] for ref in refs]
            def sendDREF(self, ref, value):
                writes.append((ref, value))
                values[ref] = [float(value)]
        with tempfile.TemporaryDirectory() as directory, patch("tools.xplane_fault_console.time.sleep"):
            path = Path(directory) / "trial.jsonl"
            console = FaultConsole(Client, path)
            injected = console.inject("engine_failure")
            self.assertEqual(injected["after"]["failures"]["engine_failure"], 6)
            self.assertEqual(console.restore(), {})
            self.assertEqual(values[FAILURES["engine_failure"]], [0.])
            self.assertEqual(values[FAILURES["generator_failure"]], [3.])
            console.inject("generator_failure")
            self.assertEqual(console.restore(), {})
            self.assertEqual(values[FAILURES["generator_failure"]], [3.])
            self.assertEqual(len(writes), 4)
            records = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records[0]["event"], "inject_requested")
            self.assertEqual(records[1]["event"], "inject_verified")
            self.assertIn("requested_at_s", records[1])
            for name in ("oil_pump_failure", "flap_actuator_failure"):
                injected = console.inject(name)
                self.assertEqual(injected["after"]["failures"][name], 6)
                self.assertIn("flaps_actual_ratio", injected["after"]["observations"])
                self.assertEqual(console.restore(), {})
                self.assertEqual(values[FAILURES[name]], [0.])
            writes_before_error = len(writes)
            values[FAILURES["engine_failure"]] = [-998.]
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                console.inject("engine_failure")
            self.assertEqual(len(writes), writes_before_error)


if __name__ == "__main__":
    unittest.main()
