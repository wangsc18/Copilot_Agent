import json
import queue
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_core.control_authority import ControlRuntimeMode
from agent_core.control_sequence_runtime import ControlSequenceRuntimeEvent
from agent_core.flight_skill_runtime import FlightSkillRuntime
from agent_core.jev_control import parse_jev_goal
from agent_core.jev_router import JevInteractionRouter
from agent_core.xplane_autopilot import READS, XPlaneAutopilot
from agent_core.xplane_interaction import XPLANE_DOMAIN
from code_test.fixtures import make_snapshot
from code_test.test_flight_skills import CASE, ToggleXPC
from external_agent_chat_ui import ExternalAgentChatApp


class OnlineSessionFixTest(unittest.TestCase):
    def test_runtime_notification_never_calls_tk_while_holding_control_lock(self):
        app = SimpleNamespace(tools=SimpleNamespace(control_backend="jev_control"),
                              control_replan_events=queue.Queue(), root=Mock(), _log_terminal=Mock())
        event = ControlSequenceRuntimeEvent("replan_required", "skill_policy_review_due", "plan", "task", {})
        lock = threading.RLock()

        def notify():
            with lock:
                ExternalAgentChatApp._on_control_sequence_event(app, event)

        worker = threading.Thread(target=notify, daemon=True)
        worker.start()
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        app.root.after.assert_not_called()
        self.assertIs(app.control_replan_events.get_nowait(), event)

    def test_readout_keeps_confident_field_instead_of_falling_back_for_extra_field(self):
        def answer(state, questions):
            answers = {name: {"choice": "omit", "confidence": 0.95} for name in questions}
            answers.update(route={"choice": "state_readout", "confidence": 1.0},
                           task_update={"choice": "none", "confidence": 0.9},
                           field_altitude_ft={"choice": "include", "confidence": 0.97},
                           field_flight_state={"choice": "include", "confidence": 0.4})
            return {"answers": answers}

        client = SimpleNamespace(ask=Mock(side_effect=answer))
        router = JevInteractionRouter(client, domain=XPLANE_DOMAIN)
        result = router.route("How high are we now?", {"available": True}, [])
        self.assertEqual(result.route, "state_readout")
        self.assertEqual(result.source, "jev")
        self.assertEqual(result.state_fields, ("altitude_ft",))
        self.assertEqual(result.to_dict()["field_confidences"]["flight_state"], 0.4)
        client.ask.assert_called_once()

    def test_complete_llm_answer_survives_optional_overlay_and_logs_real_failure(self):
        message = SimpleNamespace(content=json.dumps({"reply": "Current altitude is 1274 feet.",
                                                      "overlay": "", "extra": "ignored"}),
                                  tool_calls=[], reasoning_content="")
        complete = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")]))
        app = SimpleNamespace(model="test", client=SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=complete))), _build_messages=lambda *a, **k: [],
            _current_voice_lang=lambda: "en", _model_request_overrides=lambda: {}, _log_terminal=Mock())
        with patch.object(ExternalAgentChatApp, "_tool_schemas_for_backend", return_value=[]):
            reply, overlay, _, _ = ExternalAgentChatApp._run_llm_with_tools(app, "How high?")
            self.assertEqual(reply, "Current altitude is 1274 feet.")
            self.assertEqual(overlay, reply)
            self.assertEqual(complete.call_args.kwargs["response_format"], {"type": "json_object"})
            message.content = '{"wrong_field":"1274 feet"}'
            reply, _, _, _ = ExternalAgentChatApp._run_llm_with_tools(app, "How high?")
            self.assertIn("invalid reply format", reply)
            self.assertNotIn("in time", reply)
            self.assertTrue(any("invalid_reply_format" in call.args[0] for call in app._log_terminal.call_args_list))

    def test_airborne_review_does_not_restart_departure_or_disconnect_autopilot(self):
        fake = ToggleXPC()
        fake.values[READS["ap_type"]] = 3
        state = make_snapshot(altitude_ft=1100, airspeed_kts=75, heading_magnetic_deg=85,
                              on_ground_any=0, radio_altitude_ft=1080, flight_time_s=80,
                              sim_paused=0, sim_in_replay=0, vertical_speed_fpm=500)
        policy = json.loads(CASE.read_text(encoding="utf-8"))["policy"]
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"COPILOT_PLANNING_AIRCRAFT": "C172"}):
            runtime = FlightSkillRuntime(read_state=lambda: state, write_action=Mock(return_value={"ok": True}),
                autopilot=XPlaneAutopilot(client=fake), mode=ControlRuntimeMode.ACTIVE,
                decision_source="reference", trace_dir=temp)

            def tick():
                nonlocal state
                state = replace(state, timestamp_s=time.time(), flight_time_s=state.flight_time_s + 0.1)
                runtime._last_poll = 0
                runtime._tick(time.monotonic())

            try:
                result = runtime.authorize_and_submit("Climb and hold", parse_jev_goal(policy),
                                                      expected_current_generation=None)
                self.assertTrue(result["ok"], result)
                self.assertEqual(runtime._stage_id, "climb_hold")
                tick()
                tick()
                self.assertTrue(runtime._confirmed)
                disconnects = fake.commands.count("sim/autopilot/servos_off_any")
                for _ in range(2):
                    previous = runtime._active
                    result = runtime.submit(parse_jev_goal(policy),
                        expected_task_generation=runtime.current_task().generation,
                        predecessor_plan_id=previous.plan_id, replace_active=True)
                    self.assertTrue(result["ok"], result)
                    self.assertEqual(runtime._stage_id, "climb_hold")
                    self.assertEqual(fake.commands.count("sim/autopilot/servos_off_any"), disconnects)
                    self.assertEqual(fake.values[READS["servos_on"]], 1)
                    tick()
                self.assertFalse(any(e.reason == "departure_handoff_stage_missing" for e in runtime.drain_events()))
                runtime.write_action.assert_not_called()
            finally:
                runtime.stop()


if __name__ == "__main__":
    unittest.main()
