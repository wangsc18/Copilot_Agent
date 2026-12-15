import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_core.aircraft_systems import SYSTEM_CHANNELS, SYSTEM_COUNTS, decode_aircraft_systems
from agent_core.control_authority import ControlRuntimeMode
from agent_core.copilot_core import SituationReport
from agent_core.copilot_state_monitor import XPlaneStateReader
from agent_core.jev_autopilot_runtime import JevAutopilotRuntime
from agent_core.jev_control import parse_jev_goal
from agent_core.jev_router import JevInteractionRouter
from agent_core.semantic_watchdog import assess_attention
from agent_core.xplane_interaction import XPLANE_DOMAIN
from code_test.test_state_monitor_inputs import FakeClient
from external_agent_chat_ui import ExternalAgentChatApp, _compact_control_planner_state_context


GOAL = {
    "schema_version": 1, "objective": "Maintain altitude and heading",
    "targets": [{"field": "altitude_ft", "value": 4000, "tolerance": 50},
                {"field": "airspeed_kts", "value": 90, "tolerance": 5},
                {"field": "heading_magnetic_deg", "value": 85, "tolerance": 3}],
    "guidance": "Track the requested targets.", "review_after_s": 60,
    "stop_when_complete": False, "configuration_options": [],
}


class SystemInputsTest(unittest.TestCase):
    def test_reader_to_routing_attention_planning_and_autopilot_decisions(self):
        values = {ref: (1,) for _, ref, _ in SYSTEM_COUNTS}
        values.update({ref: ((1,) * 9 if size is not None else (1,))
                       for _, _, ref, size in SYSTEM_CHANNELS})
        values["sim/cockpit2/engine/indicators/engine_speed_rpm"] = (2300, 0, 0, 0, 0, 0, 0, 0)
        values["sim/cockpit2/engine/indicators/oil_pressure_psi"] = (-998,)
        values["sim/cockpit2/electrical/bus_volts"] = (28, 0, 0, 0, 0, 0)

        class Client(FakeClient):
            def getDREFs(self, refs):
                return [values.get(ref, row) for ref, row in zip(refs, super().getDREFs(refs))]

        client = Client()
        for name, ref in XPlaneStateReader.OPTIONAL_NUMERIC_DREFS:
            if name in {"sim_paused", "sim_in_replay", "pitch_control_ratio", "roll_control_ratio", "yaw_control_ratio"}:
                client.numeric_values[ref] = 0
        snapshot = XPlaneStateReader(client).read()
        systems = snapshot.aircraft_systems
        self.assertEqual(systems["engines"]["rpm"], [2300])
        self.assertEqual(systems["electrical"]["bus_volts"], [28])
        self.assertEqual(systems["engines"]["oil_pressure_psi"], [None])
        self.assertIn("engines.oil_pressure_psi", systems["missing_fields"])
        self.assertIsNone(decode_aircraft_systems([], timestamp_s=0)["engines"]["rpm"])
        context = {"available": True, **SituationReport("climb", 0.7, [], [], snapshot, None, None).to_prompt_dict()}
        captured = []

        class Jev:
            model, timeout_s = "mock", 1

            def configuration_error(self):
                return None

            def ask(self, state, questions):
                captured.append(state)
                choices = {"route": "control_task", "task_update": "amend_goal", "attention": "quiet"}
                return {"answers": {key: {"choice": choices.get(key, "include"), "confidence": 0.99}
                                    for key in questions}}

            def choose_tactic(self, state, goal):
                captured.append(state)
                return {"answers": {"tactic": {"choice": "follow_guidance", "confidence": 0.99},
                                    "review": {"choice": "continue", "confidence": 0.99}}}

            def _choose(self, stage, state, instructions, criteria):
                captured.append(state)
                return {"answers": {stage: {"choice": next(iter(criteria)), "confidence": 0.99}}}

        jev = Jev()
        route = JevInteractionRouter(client=jev, domain=XPLANE_DOMAIN).route("Keep this altitude", context, [])
        self.assertEqual(captured[-1]["context_groups"]["flight_dynamics"]["latest"]["aircraft_systems"], systems)
        filtered = route.filter_context(context, planning=True)
        self.assertEqual(_compact_control_planner_state_context(filtered)["latest"]["aircraft_systems"], systems)
        assess_attention(jev, filtered)
        self.assertEqual(captured[-1]["context"]["latest"]["aircraft_systems"], systems)
        with tempfile.TemporaryDirectory() as directory:
            runtime = JevAutopilotRuntime(autopilot=SimpleNamespace(), client=jev,
                read_state=lambda: snapshot, write_action=Mock(), mode=ControlRuntimeMode.SHADOW,
                trace_dir=directory)
            runtime._feedback = {"capabilities": {"altitude_hold": True, "altitude_capture": True,
                                                 "attitude_hold": False, "speed_by_pitch": False,
                                                 "autothrottle": False}}
            result = runtime.authorize_and_submit("Maintain", parse_jev_goal(GOAL), expected_current_generation=None)
            self.assertTrue(result["ok"], result)
            runtime._decide_once()
            for state in captured[-2:]:
                self.assertEqual(state["latest"]["aircraft_systems"], systems)
                self.assertEqual(state["latest"]["wind_speed_kt"], 8)
                self.assertEqual(state["latest"]["normal_load_g"], 1.02)
                self.assertIn("navigation", state)
                self.assertIn("autopilot", state)
            runtime.write_action.assert_not_called()

    def test_user_acknowledgement_and_log_only_internal_replan(self):
        logs = []
        active = {"plan_id": "old", "objective": "Maintain"}
        tools = SimpleNamespace(control_backend="jev_control", control_tool_name="execute_jev_goal",
            control_runtime=SimpleNamespace(low_level="autopilot", current_task=lambda: SimpleNamespace(generation=1)),
            control_status=lambda: {"active_plan": active},
            replace_control_task=Mock(return_value={"ok": True, "mode": "active"}),
            submit_control_artifact=Mock(return_value={"ok": True, "plan_id": "new"}))
        app = SimpleNamespace(tools=tools, _current_voice_lang=lambda: "en", _log_terminal=logs.append,
            _build_state_context=lambda: {"latest": {}, "control": {"active_plan": active}},
            _append_chat=Mock(), _speak_backend_result=Mock(), _send_overlay_to_plugin=Mock(),
            _control_replan_lock=threading.Lock())
        with patch.object(ExternalAgentChatApp, "_request_control_sequence", return_value=GOAL):
            reply, overlay, _, _ = ExternalAgentChatApp._run_initial_control_planner(app, "Maintain")
            self.assertEqual(reply, "Acknowledged. Executing your request.")
            self.assertEqual(overlay, reply)
            event = SimpleNamespace(plan_id="old", reason="strategy_review_due", details={})
            ExternalAgentChatApp._run_hidden_control_replan(app, event, 1)
        tools.submit_control_artifact.assert_called_once()
        app._append_chat.assert_not_called()
        app._speak_backend_result.assert_not_called()
        app._send_overlay_to_plugin.assert_not_called()
        self.assertTrue(any("[control_replan_result]" in entry for entry in logs))


if __name__ == "__main__":
    unittest.main()
