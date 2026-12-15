"""Offline exception path; fake API and fake XPC, no injected simulator failures."""
import copy
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_core.c172_autopilot_assist import C172AutopilotAssist
from agent_core.exception_response import EXCEPTION_TOOL, parse_exception_response
from agent_core.flight_skills import validate_keep
from agent_core.xplane_autopilot import ALT_ARM, ALT_HOLD, READS
from code_test import test_flight_task_semantics as fixtures
from external_agent_chat_ui import ExternalAgentChatApp


def intervention():
    plan = fixtures.policy([fixtures.stage("glide", [
        fixtures.skill("heading_hold", heading_deg=38),
        fixtures.skill("glide_airspeed", airspeed_kts=68),
        fixtures.skill("throttle_hold", ratio=0),
    ])], objective="Stabilize the power-off glide", user_targets=[])
    return {"action": "intervene", "notify": True, "reply": "Power loss indicated; prioritize airspeed.",
            "overlay": "Power loss", "reason": "Climb is no longer feasible",
            "evidence": ["Engine is not running", "Airspeed is falling"], "policy": plan}


class ExceptionInterventionTest(unittest.TestCase):
    setUp = fixtures.TaskSemanticsTest.setUp
    install = fixtures.TaskSemanticsTest.install
    tick = fixtures.TaskSemanticsTest.tick
    app = fixtures.TaskSemanticsTest.app
    review_args = fixtures.TaskSemanticsTest.review_args

    def test_worker_interrupts_old_task_and_writes_native_ap_glide(self):
        self.install(fixtures.policy([fixtures.stage("hold", fixtures.bundle())]))
        self.tick()
        old = self.runtime._active
        reference = self.review_args()
        self.assertTrue(self.fake.values[READS["mode_bits"]] & ALT_HOLD)
        # X-Plane toggles individual mode bits on dataref writes.
        send = self.fake.sendDREF
        def toggle(ref, value):
            if ref == READS["mode_bits"]:
                self.fake.values[ref] = int(self.fake.values[ref]) ^ int(value)
                self.fake.writes.append((ref, value))
            else:
                send(ref, value)
        self.fake.sendDREF = toggle
        self.fake.values[READS["mode_bits"]] |= ALT_ARM
        app = self.app()
        response = fixtures.response(intervention(), tool=True)
        response.choices[0].message.tool_calls[0].function.name = EXCEPTION_TOOL
        app.client.chat.completions.create.return_value = response
        app._stop_background = threading.Event()
        event = SimpleNamespace(semantic_context={"context": {"control": self.runtime.status()},
                                                  "timestamp_s": self.wall})
        app.proactive_events = Mock()
        app.proactive_events.get.return_value = event
        app.proactive_events.task_done.side_effect = app._stop_background.set
        app.proactive_watchdog = Mock()
        app._append_chat = Mock()
        with patch.dict("os.environ", {"JEV_EXCEPTION_CONTROL": "1"}), patch.object(
                ExternalAgentChatApp, "_speak_proactive_result") as speak:
            app._run_proactive_worker()
        self.assertIsNone(getattr(app, "last_llm_error", None))
        self.assertEqual(app.client.chat.completions.create.call_count, 1)
        self.assertEqual(self.runtime._stage_id, "glide")
        self.assertGreater(self.runtime.current_task().generation, reference["expected_task_generation"])
        saved = self.runtime.status()["intervention"]
        self.assertEqual(saved["suspended_task"]["plan"]["plan_id"], old.plan_id)
        self.assertFalse(saved["automatic_resume"])
        app._append_chat.assert_called_once()
        self.assertEqual(app.state.history[-1]["role"], "assistant")
        self.assertIn("Power loss", app.state.history[-1]["content"])
        speak.assert_called_once()
        self.assertFalse(self.runtime.submit(old, **reference)["ok"])
        self.tick(airspeed_kts=68, vertical_speed_fpm=-700, roll_deg=0)
        command = self.runtime._effective_command
        self.assertEqual(command["vertical"], "vs")
        self.assertFalse(command["capture_altitude"])
        self.assertNotIn("altitude_ft", command["targets"])
        self.assertLess(self.fake.values[READS["vertical_speed_fpm"]], 0)
        self.assertFalse(self.fake.values[READS["mode_bits"]] & (ALT_HOLD | ALT_ARM))
        self.assertNotEqual(self.runtime.status()["skill_feedback"]["glide_airspeed"]["status"], "target_reached")
        for _ in range(5):
            self.tick(airspeed_kts=68, vertical_speed_fpm=-700, roll_deg=0)
        self.assertEqual(self.runtime.status()["skill_feedback"]["glide_airspeed"]["status"], "target_reached")
        self.tick(roll_deg=20)
        self.assertEqual(self.runtime.status()["skill_feedback"]["glide_airspeed"]["status"], "waiting_confirmation")
        self.install(fixtures.policy([fixtures.stage("resume", fixtures.bundle())]))
        self.assertIsNone(self.runtime.status()["intervention"])

    def test_late_assessment_cannot_override_new_user_task(self):
        self.install(fixtures.policy([fixtures.stage("hold", fixtures.bundle())]))
        app = self.app()
        response = fixtures.response(intervention(), tool=True)
        response.choices[0].message.tool_calls[0].function.name = EXCEPTION_TOOL
        app.client.chat.completions.create.return_value = response
        assessment, reference = app._request_exception_assessment(SimpleNamespace(semantic_context={}))
        self.install(fixtures.policy([fixtures.stage("new_task", fixtures.bundle(1200))]))
        self.assertEqual(app._apply_exception_assessment(assessment, reference)["error"], "stale_task_generation")
        self.assertEqual(self.runtime._stage_id, "new_task")

    def test_glide_feedback_direction_and_non_actuating_assessments(self):
        values = []
        for speed in (55, 68, 80):
            assist = C172AutopilotAssist()
            result = assist.glide({"targets": {"altitude_ft": 1500}, "vertical": "alt"}, 68,
                                  replace(self.state, airspeed_kts=speed), 0.1)
            values.append(result["targets"]["vertical_speed_fpm"])
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])
        self.assertTrue(all(-2000 <= v <= -150 for v in values))
        self.install(fixtures.policy([fixtures.stage("hold", fixtures.bundle())]))
        app = self.app()
        active = self.runtime._active
        for action in ("observe", "advise"):
            raw = {**intervention(), "action": action, "notify": action == "advise", "policy": None}
            self.assertIsNone(app._apply_exception_assessment(parse_exception_response(raw), {}))
            self.assertIs(self.runtime._active, active)
        invalid = copy.deepcopy(intervention())
        invalid["evidence"] = []
        with self.assertRaises(ValueError):
            parse_exception_response(invalid)
        raw = {"schema_version": 3, "update": "keep", "review_after_s": 60}
        self.assertEqual(validate_keep({**raw, "objective": "metadata", "user_targets": []}), raw)
        with self.assertRaises(ValueError):
            validate_keep({**raw, "stages": []})


if __name__ == "__main__":
    unittest.main()
