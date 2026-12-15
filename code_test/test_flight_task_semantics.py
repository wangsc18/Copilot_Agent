"""Focused offline acceptance for staged holds, request identity and semantic fallback."""
import copy
import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_core.agent_tools import AgentToolBridge, ChatState
from agent_core.control_authority import ControlRuntimeMode
from agent_core.control_backend import ControlBackend
from agent_core.flight_skill_runtime import FlightSkillRuntime
from agent_core.flight_skills import parse_policy, skill_tool_schema
from agent_core.jev_control import parse_jev_goal
from agent_core.jev_router import JevInteractionRouter, JevRoutingDecision
from agent_core.proactive_speech import CommunicationMemory, SupervisionBrief
from agent_core.xplane_autopilot import ALT_HOLD, READS, XPlaneAutopilot
from agent_core.xplane_interaction import XPLANE_DOMAIN
from code_test.fixtures import make_snapshot
from code_test.test_jev_autopilot_runtime import FakeXPC
from external_agent_chat_ui import ExternalAgentChatApp


def skill(name, **params):
    return {"skill": name, "params": params}


def stage(name, skills, transitions=None):
    return {"id": name, "intent": name, "skills": skills, "transitions": transitions or []}


def bundle(altitude=1500, heading=38):
    return [skill("heading_hold", heading_deg=heading),
            skill("altitude_capture", altitude_ft=altitude, max_vs_fpm=500),
            skill("throttle_hold", ratio=0.7)]


def hold_transition(name, to):
    return {"to": to, "all": [{"skill": name, "status": "target_reached"}], "stable_for_s": 10}


def policy(stages, **kwargs):
    return {"schema_version": 3, "objective": "Hold then descend", "update": "replace",
            "initial_stage": stages[0]["id"], "stages": stages, "review_after_s": 60, **kwargs}


def response(payload, *, tool=False):
    message = SimpleNamespace(content=None if tool else json.dumps(payload), reasoning_content="",
        tool_calls=[SimpleNamespace(id="call", function=SimpleNamespace(
            name="execute_jev_goal", arguments=json.dumps(payload)))] if tool else [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


class TaskSemanticsTest(unittest.TestCase):
    def setUp(self):
        self.wall = time.time()
        self.clock = 1000.0
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict("os.environ", {"COPILOT_PLANNING_AIRCRAFT": "C172",
                         "JEV_LOW_LEVEL": "autopilot", "JEV_AP_EXECUTION": "skills"})
        env.start()
        self.addCleanup(env.stop)
        for name, clock in (("time", lambda: self.wall), ("monotonic", lambda: self.clock)):
            timer = patch("agent_core.flight_skill_runtime.time." + name, side_effect=clock)
            timer.start()
            self.addCleanup(timer.stop)
        self.state = make_snapshot(timestamp_s=self.wall, altitude_ft=1500, vertical_speed_fpm=0,
            heading_magnetic_deg=38, on_ground_any=0, radio_altitude_ft=1400,
            flight_time_s=100, sim_paused=0, sim_in_replay=0, sim_speed_actual=1)
        self.fake = FakeXPC()
        self.fake.values[READS["ap_type"]] = 3
        self.fake.values[READS["held_altitude_ft"]] = 1500
        self.runtime = FlightSkillRuntime(read_state=lambda: self.state,
            write_action=lambda plan: {"ok": True}, autopilot=XPlaneAutopilot(client=self.fake),
            mode=ControlRuntimeMode.ACTIVE, decision_source="reference", trace_dir=self.temp.name)
        self.addCleanup(self.runtime.stop)
        self.bridge = AgentToolBridge.__new__(AgentToolBridge)
        self.bridge.control_backend = ControlBackend.JEV_CONTROL
        self.bridge.control_runtime = self.runtime

    def install(self, raw):
        task = self.runtime.current_task()
        result = self.runtime.authorize_and_submit(raw["objective"], parse_jev_goal(raw),
            expected_current_generation=task.generation if task else None)
        self.assertTrue(result["ok"], result)
        return result

    def tick(self, seconds=1, *, sim_delta=None, **changes):
        self.clock += seconds
        self.wall += seconds
        self.state = replace(self.state, **{"timestamp_s": self.wall,
            "flight_time_s": self.state.flight_time_s + (seconds if sim_delta is None else sim_delta), **changes})
        self.runtime._tick(self.clock)

    def elapsed(self):
        return self.runtime.status()["transition_holds"][0]["elapsed_s"]

    def review_args(self):
        return {"expected_task_generation": self.runtime.current_task().generation,
                "predecessor_plan_id": self.runtime._active.plan_id,
                "expected_stage_revision": self.runtime._stage_revision, "replace_active": True}

    def app(self):
        app = ExternalAgentChatApp.__new__(ExternalAgentChatApp)
        app.tools = self.bridge
        app.model = "offline-fake"
        app.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock())))
        app._model_request_overrides = lambda: {}
        app._build_state_context = lambda: {"latest": {"heading_magnetic_deg": self.state.heading_magnetic_deg,
            "altitude_ft": self.state.altitude_ft}, "control": self.runtime.status()}
        app._current_voice_lang = lambda: "en"
        app._current_ui_lang = lambda: "en"
        app._log_terminal = Mock()
        app._control_replan_seen = set()
        app._control_replan_lock = threading.Lock()
        app._control_replan_inflight = False
        app.state = ChatState()
        app.supervision = SupervisionBrief()
        app.communication = CommunicationMemory()
        app._chat_timeout_s = 8
        app.root = SimpleNamespace(after=lambda _, callback: callback())
        app.voice = SimpleNamespace(transition=Mock())
        app._show_backend_agent_reply = False
        app._show_backend_reply_for_voice_tasks = False
        app._set_status = Mock()
        app._send_overlay_to_plugin = Mock()
        app._drain_pending_voice_prompt = Mock()
        app._drain_bg_summaries = lambda: []
        return app

    def test_altitude_hold_counts_sim_seconds_and_keep_preserves_progress(self):
        raw = policy([stage("hold", bundle(), [hold_transition("altitude_capture", "descend")]),
                      stage("descend", bundle(1200))])
        self.install(raw)
        self.tick()  # Execute before considering any transition.
        self.tick()  # First confirming observation starts at zero.
        for _ in range(4):
            self.tick()
        self.assertEqual(self.elapsed(), 4)
        self.tick(sim_paused=1, sim_delta=100)
        self.tick(seconds=30, sim_paused=1, sim_delta=100)
        self.assertEqual(self.elapsed(), 4)
        active, revision, writes = self.runtime._active, self.runtime._stage_revision, list(self.fake.writes)
        app = self.app()
        app.client.chat.completions.create.return_value = response(
            {"schema_version": 3, "update": "keep", "review_after_s": 45}, tool=True)
        event = SimpleNamespace(plan_id=active.plan_id, task_id=self.runtime.current_task().task_id,
                                reason="skill_policy_review_due", details={})
        app._run_hidden_control_replan(event, self.runtime.current_task().generation)
        self.assertIs(self.runtime._active, active)
        self.assertEqual(self.runtime._stage_revision, revision)
        self.assertEqual(self.fake.writes, writes)
        self.assertEqual(self.runtime._review_after_s, 45)
        self.assertEqual(self.elapsed(), 4)
        # Identical replacement also preserves execution state and timing.
        self.assertTrue(self.bridge.submit_control_artifact(active.to_dict(), **self.review_args())["ok"])
        parse_policy(self.runtime._active.to_dict())  # Legacy policy remains readable after review.
        self.assertEqual(self.runtime._stage_revision, revision)
        self.tick(sim_paused=0, sim_delta=100)
        self.assertEqual(self.elapsed(), 4)
        stale_review = self.review_args()
        for _ in range(5):
            self.tick()
        self.assertEqual(self.runtime._stage_id, "hold")
        self.assertEqual(self.elapsed(), 9)
        self.tick()
        self.assertEqual(self.runtime._stage_id, "descend")
        self.assertEqual(self.runtime._effective_command["targets"]["altitude_ft"], 1200)
        rejected = self.bridge.submit_control_artifact(raw, **stale_review)
        self.assertEqual(rejected["error"], "stale_stage_revision")

    def test_flaps_require_successful_write_then_fresh_actual_readback(self):
        raw = policy([stage("extend", [skill("set_flaps", ratio=0.333)], [hold_transition("set_flaps", "retract")]),
                      stage("retract", [skill("set_flaps", ratio=0)])])
        self.state = replace(self.state, actual_flap_ratio=0.333)
        self.install(raw)
        self.assertEqual(self.runtime._stage_id, "extend")
        with patch.object(self.runtime.autopilot, "configure", return_value={"ok": False}):
            with self.assertRaisesRegex(RuntimeError, "configuration write failed"):
                self.tick()
        self.assertEqual(self.runtime._config_applied, {})
        self.tick(actual_flap_ratio=None)
        self.tick(actual_flap_ratio=None)
        self.assertEqual(self.runtime.status()["skill_feedback"]["set_flaps"]["status"], "waiting_confirmation")
        self.assertEqual(self.elapsed(), 0)
        self.tick(actual_flap_ratio=0.333)
        self.assertEqual(self.elapsed(), 0)
        for _ in range(3):
            self.tick()
        self.tick(actual_flap_ratio=0.1)
        self.assertEqual(self.elapsed(), 0)
        self.tick(actual_flap_ratio=0.333)
        for _ in range(9):
            self.tick()
        self.assertEqual(self.runtime._stage_id, "extend")
        self.tick()
        self.assertEqual(self.runtime._stage_id, "retract")
        flap_writes = [v for ref, v in self.fake.writes if ref == "sim/flightmodel/controls/flaprqst"]
        self.assertEqual(flap_writes, [0.333, 0])

    def test_relative_heading_duplicate_review_and_new_request(self):
        self.install(policy([stage("hold", bundle())]))
        self.tick()
        app = self.app()
        first = app._new_user_request("Turn east by 30 degrees")
        amendment = policy([stage("edit", [skill("heading_hold", heading_deg=68)])], update="amend",
            objective="Maintain 1500 ft and heading 68 degrees", user_targets=[{
                "stage_id": "edit", "skill": "heading_hold", "param": "heading_deg", "value": 68,
                "basis": "actual_heading", "delta_deg": 30, "source_text": "Turn east by 30 degrees"}])
        self.state = replace(self.state, heading_magnetic_deg=45)  # Planner latency must not move the reference.
        app.client.chat.completions.create.return_value = response(amendment, tool=True)
        reply = app._run_initial_control_planner(first["user_text"], request_id=first["request_id"])
        self.assertIn("Plan accepted", reply[0])
        self.assertEqual(self.runtime._stage()["skills"][0]["params"]["heading_deg"], 68)
        self.assertEqual(self.runtime.current_task().description, amendment["objective"])
        self.assertIn("heading_deg=68", self.runtime._stage()["intent"])
        active = self.runtime._active
        self.assertEqual(app._run_initial_control_planner(first["user_text"], request_id=first["request_id"]), reply)
        self.assertEqual(app.client.chat.completions.create.call_count, 1)
        duplicate = self.runtime.authorize_and_submit("duplicate", active, expected_current_generation=None)
        self.assertTrue(duplicate["deduped"])
        self.assertIs(self.runtime._active, active)
        bad_review = copy.deepcopy(active.to_dict())
        bad_review["stages"][0]["skills"][0]["params"]["heading_deg"] = 98
        bad_review["user_targets"][0]["value"] = 98
        refused = self.bridge.submit_control_artifact(bad_review, **self.review_args())
        self.assertFalse(refused["ok"])
        self.assertIs(self.runtime._active, active)
        self.assertTrue(self.bridge.submit_control_artifact(active.to_dict(), **self.review_args())["ok"])
        self.state = replace(self.state, heading_magnetic_deg=68)
        second = app._new_user_request("Turn another 30 degrees")
        self.assertNotEqual(first["request_id"], second["request_id"])
        amendment["stages"][0]["skills"][0]["params"]["heading_deg"] = 98
        amendment["user_targets"][0]["value"] = 98
        amendment["objective"] = "Maintain 1500 ft and heading 98 degrees"
        app.client.chat.completions.create.return_value = response(amendment, tool=True)
        app._run_initial_control_planner(second["user_text"], request_id=second["request_id"])
        self.assertEqual(self.runtime._stage()["skills"][0]["params"]["heading_deg"], 98)

    def test_capture_boundary_stale_data_clock_replay_and_target_reset(self):
        raw = policy([stage("hold", bundle(), [hold_transition("altitude_capture", "descend")]),
                      stage("descend", bundle(1200))])
        self.state = replace(self.state, altitude_ft=1485)
        self.fake.values[READS["held_altitude_ft"]] = 1485
        self.install(raw)
        self.tick()
        self.assertEqual(self.runtime.assist.hold_target, 1500)
        self.assertTrue(self.fake.values[READS["mode_bits"]] & ALT_HOLD)
        self.tick()
        feedback = self.runtime.status()["skill_feedback"]["altitude_capture"]
        self.assertEqual(feedback["status"], "target_reached")
        self.assertEqual(feedback["actual_altitude_ft"], 1485)
        for interruption in ("stale", "replay", "rollback", "jump", "gap"):
            with self.subTest(interruption=interruption):
                self.tick()
                self.tick()
                self.assertGreater(self.elapsed(), 0)
                if interruption == "stale":
                    self.tick(timestamp_s=self.wall - 10)
                elif interruption == "replay":
                    self.tick(sim_in_replay=1)
                elif interruption == "rollback":
                    self.tick(sim_delta=-10)
                elif interruption == "jump":
                    self.tick(sim_delta=100)
                else:
                    self.tick(seconds=10)
                self.assertEqual(self.elapsed(), 0)
                self.assertEqual(self.runtime._stage_id, "hold")
                self.tick(sim_in_replay=0)
        self.tick()
        edit = policy([stage("edit", [skill("altitude_capture", altitude_ft=1800, max_vs_fpm=500)])], update="amend")
        self.install(edit)
        self.assertEqual(self.elapsed(), 0)
        self.tick()
        self.tick()
        self.assertEqual(self.runtime.status()["skill_feedback"]["altitude_capture"]["status"], "waiting_confirmation")
        malformed = copy.deepcopy(raw)
        malformed["stages"][0]["transitions"][0]["stable_for_s"] = -1
        with self.assertRaises(ValueError):
            parse_policy(malformed)
        old = copy.deepcopy(raw)
        old["stages"][0]["transitions"][0] = {"to": "descend", "all": [{"field": "altitude_ft", "op": "ge", "value": 1500}]}
        self.assertEqual(parse_policy(old)["stages"][0]["transitions"][0]["stable_for_s"], 0)
        self.assertEqual(skill_tool_schema()["function"]["name"], "execute_jev_goal")

    def test_jev_failure_routes_control_to_planner_and_questions_to_reply(self):
        app = self.app()
        client = SimpleNamespace(ask=Mock(side_effect=RuntimeError("503 Service Unavailable")))
        app.jev_router = JevInteractionRouter(client=client, domain=XPLANE_DOMAIN)
        route_control = {"route": "control_task", "task_update": "replace_goal", "state_fields": [], "context_groups": []}
        takeoff = policy([stage("roll", [skill("ground_track", heading_deg=38),
                          skill("throttle_hold", ratio=1), skill("parking_brake", enabled=0)])], user_targets=[])
        self.state = replace(self.state, on_ground_any=1, radio_altitude_ft=0)
        app.client.chat.completions.create.side_effect = [response(route_control), response(takeoff, tool=True)]
        app._run_fast_then_slow_turn("Take off", source="chat")
        calls = app.client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertNotIn("tools", calls[0].kwargs)
        self.assertEqual(calls[0].kwargs["max_tokens"], 400)
        self.assertEqual(calls[1].kwargs["tool_choice"]["function"]["name"], "execute_jev_goal")
        self.assertEqual(calls[1].kwargs["max_tokens"], 1600)
        self.assertLessEqual(calls[1].kwargs["timeout"], 20)
        self.assertEqual(self.runtime._stage_id, "roll")
        active = self.runtime._active
        app.client.chat.completions.create.reset_mock()
        route_query = {"route": "reasoning", "task_update": "none", "state_fields": [], "context_groups": []}
        app._build_messages = lambda *args, **kwargs: []
        app.client.chat.completions.create.side_effect = [response(route_query), response({"reply": "The plan is accepted.", "overlay": "Accepted"})]
        app._run_fast_then_slow_turn("Why haven't we taken off yet?", source="chat")
        self.assertIs(self.runtime._active, active)
        self.assertEqual(app.client.chat.completions.create.call_count, 2)
        self.assertTrue(all("tools" not in call.kwargs for call in app.client.chat.completions.create.call_args_list))
        app.client.chat.completions.create.side_effect = RuntimeError("routing timed out")
        app._run_fast_then_slow_turn("Turn right", source="chat")
        self.assertIs(self.runtime._active, active)
        self.assertIn("not processed", app.state.history[-1]["content"])
        # Low-confidence Jev results take the same independent fallback path.
        app.jev_router = SimpleNamespace(route=lambda *args: JevRoutingDecision(
            "reasoning", source="llm_fallback", error="low_semantic_confidence", domain=XPLANE_DOMAIN))
        app.client.chat.completions.create.side_effect = [response(route_query), response({"reply": "Still on the ground.", "overlay": "On ground"})]
        app._run_fast_then_slow_turn("Why are we still on the ground?", source="chat")
        self.assertIs(self.runtime._active, active)


if __name__ == "__main__":
    unittest.main()
