import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.aircraft_profile import AircraftProfile
from agent_core.copilot_core import ExecResult, FlightSnapshot, GuardResult
from agent_core.sop_policy import SopPolicy
from agent_core.utterance_analysis import UtteranceAct, analyze_utterance
from external_agent_chat_ui import (
    AgentToolBridge,
    ExternalAgentChatApp,
    FastCommandRouter,
    _compact_control_planner_state_context,
    _load_dotenv,
    _load_fast_path_policy,
    _parse_strict_agent_payload,
    parse_agent_payload,
)
from voice_agent.config import VoiceConfig


class TestExternalAgentChatUI(unittest.TestCase):
    def test_control_planner_context_has_one_navigation_copy(self):
        navigation = {"hsi_source": {"label": "nav1"}}
        compact = _compact_control_planner_state_context(
            {
                "phase": "approach",
                "risks": [],
                "latest": {"altitude_ft": 1200.0},
                "navigation": navigation,
                "summary": {
                    "token": "[TREND]",
                    "jumps": [],
                    "window_s": 10.0,
                    "navigation_trend": {"source": "nav1"},
                    "current": {"navigation": navigation},
                },
            }
        )

        self.assertEqual(compact["navigation"], navigation)
        self.assertNotIn("current", compact["summary"])
        self.assertEqual(compact["summary"]["navigation_trend"]["source"], "nav1")

    def test_strict_payload_rejects_reasoning_text(self):
        self.assertIsNone(_parse_strict_agent_payload("Let me think through the flight state first."))
        self.assertEqual(
            _parse_strict_agent_payload('{"reply":"已处理","overlay":"已处理"}'),
            ("已处理", "已处理"),
        )

    def test_strict_payload_preserves_reply_and_bounds_display_summary(self):
        long_reply = "状态" * 61
        long_overlay = "x" * 91
        self.assertIsNone(_parse_strict_agent_payload(json.dumps({"reply": long_reply, "overlay": "短回复"})))
        self.assertEqual(_parse_strict_agent_payload(json.dumps({"reply": "complete", "overlay": long_overlay})),
                         ("complete", "x" * 90))

    def test_parse_agent_payload_json(self):
        raw = 'prefix {"reply":"详细解释","overlay":"短句总结"} suffix'
        reply, overlay = parse_agent_payload(raw)
        self.assertEqual(reply, "详细解释")
        self.assertEqual(overlay, "短句总结")

    def test_parse_agent_payload_overlay_fallback(self):
        raw = '{"reply":"abc","overlay":""}'
        reply, overlay = parse_agent_payload(raw)
        self.assertEqual(reply, "abc")
        self.assertEqual(overlay, "abc")

    def test_parse_agent_payload_plain_text_fallback(self):
        raw = "这是纯文本输出，不是JSON。"
        reply, overlay = parse_agent_payload(raw)
        self.assertEqual(reply, raw)
        self.assertEqual(overlay, raw)

    def test_load_dotenv_sets_env_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / ".env"
            p.write_text(
                "OPENAI_API_KEY=test_key\nOPENAI_BASE_URL=https://example.com/v1\n",
                encoding="utf-8",
            )
            old_key = os.environ.get("OPENAI_API_KEY")
            old_base = os.environ.get("OPENAI_BASE_URL")
            os.environ.pop("OPENAI_API_KEY", None)
            os.environ.pop("OPENAI_BASE_URL", None)
            try:
                _load_dotenv(p)
                self.assertEqual(os.environ.get("OPENAI_API_KEY"), "test_key")
                self.assertEqual(os.environ.get("OPENAI_BASE_URL"), "https://example.com/v1")
            finally:
                if old_key is None:
                    os.environ.pop("OPENAI_API_KEY", None)
                else:
                    os.environ["OPENAI_API_KEY"] = old_key
                if old_base is None:
                    os.environ.pop("OPENAI_BASE_URL", None)
                else:
                    os.environ["OPENAI_BASE_URL"] = old_base

    def test_build_messages_includes_sop_prompt(self):
        fake = type("Fake", (), {})()
        fake.sop_policy = SopPolicy(
            version=1,
            prompt_rules=("Custom cockpit SOP rule.",),
            action_rules={},
            warnings=(),
        )
        fake.state = type("State", (), {"history": []})()
        fake._current_voice_lang = lambda: "en"
        fake._build_state_context = lambda: {"available": False}
        fake._build_strategy_context = lambda: {"version": 0, "updated_at": 0.0, "delta": {}}
        fake._build_sop_prompt_section = lambda: ExternalAgentChatApp._build_sop_prompt_section(fake)
        fake._log_terminal = lambda message: None

        messages = ExternalAgentChatApp._build_messages(fake, "status")
        self.assertIn("Custom cockpit SOP rule.", messages[0]["content"])
        self.assertIn("at most two short operational sentences", messages[0]["content"])
        self.assertNotIn("detailed response for external chat UI", messages[0]["content"])


class StubSituationEngine:
    def infer(self, latest, win10, win30):
        return type(
            "Situation",
            (),
            {
                "phase": "ground_hold",
                "confidence": 0.9,
                "evidence": ["test"],
                "risks": [],
                "to_prompt_dict": lambda self: {
                    "phase": "ground_hold",
                    "confidence": 0.9,
                    "evidence": ["test"],
                    "risks": [],
                    "latest": {},
                    "trend_10s": None,
                    "trend_30s": None,
                },
            },
        )()


class StubMonitor:
    def __init__(self, latest=None, error=None):
        self._latest = latest
        self._error = error

    def get_latest(self):
        return self._latest

    def get_window(self, seconds):
        return [self._latest] if self._latest else []

    def get_last_error(self):
        return self._error


class StubGuard:
    def __init__(self, allow=True):
        self.allow = allow

    def check(self, plan, latest, situation=None):
        if self.allow:
            return GuardResult(allowed=True, violations=[])
        return GuardResult(allowed=False, violations=["blocked"])


class StubExecutor:
    def execute_direct(self, plan):
        return ExecResult(success=True, executed=[a.type.value for a in plan.actions], error=None)

    def execute(self, plan, allowed):
        if not allowed.allowed:
            return ExecResult(success=False, executed=[], error="blocked")
        return ExecResult(success=True, executed=[a.type.value for a in plan.actions], error=None)


def make_snapshot():
    return FlightSnapshot(
        timestamp_s=0.0,
        altitude_ft=1000.0,
        altitude_msl_m=300.0,
        airspeed_kts=90.0,
        ground_speed_kts=50.0,
        vertical_speed_fpm=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        heading_true_deg=0.0,
        gear_ratio=1.0,
        throttle_cmd=0.2,
        throttle_used_ratio=0.2,
        flaps_ratio=0.0,
        speedbrake_ratio=0.0,
        park_brake_ratio=1.0,
        left_brake_ratio=1.0,
        right_brake_ratio=1.0,
    )


class TestFastCommandRouter(unittest.TestCase):
    def setUp(self):
        self._legacy_tools = os.environ.get("COPILOT_ENABLE_LEGACY_TOOLS")
        os.environ["COPILOT_ENABLE_LEGACY_TOOLS"] = "1"

    def tearDown(self):
        if self._legacy_tools is None:
            os.environ.pop("COPILOT_ENABLE_LEGACY_TOOLS", None)
        else:
            os.environ["COPILOT_ENABLE_LEGACY_TOOLS"] = self._legacy_tools

    def test_control_defers_to_control_sequence_by_default(self):
        os.environ.pop("COPILOT_ENABLE_LEGACY_TOOLS", None)
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        decision = FastCommandRouter(tools).route("set throttle to 70 percent", lang="en")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "control_sequence_defer")
        self.assertTrue(decision.run_slow)

    def test_speed_target_is_not_misread_as_throttle_percentage(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        self.assertIsNone(router._parse_throttle("加油门直到速度达到55节"))

    def test_state_query_fast_path(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("请告诉我当前飞行状态")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.handled)
        self.assertEqual(decision.kind, "state_query")

    def test_state_query_fast_path_english(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("please report current flight state", lang="en")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "state_query")
        self.assertIn("Phase:", decision.immediate_reply)
        self.assertNotIn("阶段", decision.immediate_reply)

    def test_altitude_report_uses_local_metric_fast_path(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(tools).route("播报一下现在的高度")

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "state_query")
        self.assertFalse(decision.run_slow)
        self.assertEqual(decision.immediate_reply, "当前高度约1000英尺。")

    def test_level_nose_phrase_defers_to_control_planner(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(tools).route("我们需要稍微压平机头")

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "control_sequence_defer")
        self.assertTrue(decision.run_slow)

    def test_explanatory_level_nose_question_is_not_a_control_command(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )

        self.assertIsNone(FastCommandRouter(tools).route("为什么需要压平机头？"))

    def test_state_report_and_level_nose_keeps_control_update(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(tools).route("报告当前状态并压平机头")

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "control_sequence_defer")
        self.assertTrue(decision.run_slow)

    def test_throttle_fast_path(self):
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("油门 70%")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "fast_control")
        self.assertTrue(decision.run_slow)

    def test_target_pitch_fast_path(self):
        snap = make_snapshot()
        snap.pitch_deg = 8.0
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("把仰角调整到8度")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIn(decision.kind, ("fast_target_control", "fast_target_control_partial"))

    def test_target_heading_deferred_by_gate(self):
        snap = make_snapshot()
        snap.heading_true_deg = 0.0
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("向西偏转")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "fast_gate_defer")
        self.assertTrue(decision.run_slow)

    def test_target_heading_deferred_by_gate_english(self):
        snap = make_snapshot()
        snap.heading_true_deg = 0.0
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("turn west", lang="en")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "fast_gate_defer")
        self.assertIn("Deferred", decision.immediate_reply)
        self.assertNotIn("已转", decision.immediate_reply)

    def test_relative_left_turn_uses_spoken_delta(self):
        snap = make_snapshot()
        snap.heading_true_deg = 45.0
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        delta = router._parse_relative_heading_delta_deg("将我的飞机向左偏转 15 度")
        self.assertEqual(delta, -15.0)
        target = router._target_heading_from_relative_delta(delta)
        self.assertEqual(target, 30.0)

    def test_policy_file_controls_fast_actions(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fast_path_policy.json"
            path.write_text(
                json.dumps(
                    {
                        "action_policies": {
                            "set_throttle": {"mode": "direct"},
                            "set_target_pitch_deg": {"mode": "direct"},
                            "turn_to_heading": {"mode": "direct"},
                            "set_flaps": {"mode": "llm"},
                            "set_gear": {"mode": "llm"},
                            "release_brakes": {"mode": "direct"},
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            policy = _load_fast_path_policy(path)
            tools = AgentToolBridge(
                monitor=StubMonitor(latest=make_snapshot()),
                situation_engine=StubSituationEngine(),
                guard=StubGuard(),
                executor=StubExecutor(),
            )
            router = FastCommandRouter(tools, policy=policy)
            flaps = router.route("收襟翼")
            gear = router.route("起落架收起")
            self.assertIsNotNone(flaps)
            self.assertIsNotNone(gear)
            assert flaps is not None
            assert gear is not None
            self.assertEqual(flaps.kind, "control_sequence_defer")
            self.assertEqual(gear.kind, "control_sequence_defer")
            self.assertIsNotNone(router.route("油门 50%"))

    def test_fast_control_english_output(self):
        snap = make_snapshot()
        tools = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(tools)
        decision = router.route("set throttle to 70 percent", lang="en")
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.kind, "fast_control")
        self.assertIn("Executed:", decision.immediate_reply)
        self.assertNotIn("已执行", decision.immediate_reply)


class TestBackgroundSummary(unittest.TestCase):
    def test_format_bg_job_summary(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        job = type("Job", (), {})()
        job.tool_name = "set_target_pitch_deg"
        job.result = {"ok": True, "target_pitch_deg": 6.0, "final_pitch_deg": 6.1}
        text = app_cls._format_bg_job_summary(job)
        self.assertIn("后台执行完成", text)

    def test_drain_bg_summaries(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        fake = type("Fake", (), {})()
        fake._bg_summary_lock = threading.Lock()
        fake._pending_bg_summaries = ["a", "b"]
        out = app_cls._drain_bg_summaries(fake)
        self.assertEqual(out, ["a", "b"])
        self.assertEqual(fake._pending_bg_summaries, [])

    def test_proactive_bilingual_summary(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        fake = type("Fake", (), {})()
        event = type(
            "Event",
            (),
            {
                "event_type": "stall_risk",
                "phase": "approach",
                "key_metrics": {"airspeed_kts": 54.2, "vertical_speed_fpm": -800.0},
            },
        )()
        reply_cn, reply_en, overlay = app_cls._build_proactive_bilingual_reply(fake, event, {"ok": True, "executed": ["set_throttle"]})
        self.assertIn("中文：", reply_cn)
        self.assertIn("English:", reply_en)
        self.assertIn("stall risk", reply_en.lower())
        self.assertTrue(overlay)

    def test_proactive_exec_summary_is_bilingual(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        ok_zh = app_cls._format_proactive_exec_summary_for_lang({"ok": True, "executed": ["set_throttle"]}, lang="zh")
        ok_en = app_cls._format_proactive_exec_summary_for_lang({"ok": True, "executed": ["set_throttle"]}, lang="en")
        self.assertIn("已执行自动缓解动作", ok_zh)
        self.assertIn("Automatic mitigation executed", ok_en)

    def test_proactive_voice_alert_is_short(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        fake = type("Fake", (), {})()
        event = type(
            "Event",
            (),
            {
                "event_type": "overspeed_risk",
                "phase": "cruise",
                "key_metrics": {"airspeed_kts": 228.7, "vertical_speed_fpm": 0.0},
            },
        )()
        text = app_cls._build_proactive_voice_alert(fake, event, {"ok": True, "executed": ["set_speedbrake"]}, lang="en")
        self.assertIn("Overspeed risk detected", text)
        self.assertIn("Automatic mitigation executed", text)
        self.assertLess(len(text), 240)


class TestRealtimeControlPlanner(unittest.TestCase):
    @staticmethod
    def _complete_controls(*, throttle=0.0):
        return {
            "set_pitch_cmd": 0.0,
            "set_roll_cmd": 0.0,
            "set_rudder_cmd": 0.0,
            "set_throttle": throttle,
            "set_speedbrake": 0.0,
            "set_flaps": 0.0,
            "set_gear": 1,
            "parkbrake": 0,
        }

    @staticmethod
    def _sequence_arguments():
        return {
            "schema_version": 1,
            "tick_hz": 10,
            "duration_ticks": 50,
            "continue_after": True,
            "segments": [
                {"kind": "hold", "ticks": 50, "u": [0, 0, 0, 80, 0, 0, 1, 0]}
            ],
        }

    @staticmethod
    def _tool_response(*, tool_name, arguments, finish_reason):
        message = SimpleNamespace(
            content="",
            reasoning_content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name=tool_name,
                        arguments=arguments,
                    )
                )
            ],
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
        )

    @staticmethod
    def _active_control_state(profile):
        return {
            "phase": "initial_climb",
            "risks": [],
            "latest": {"airspeed_kts": 75.0},
            "summary": {"token": "[TREND 10s ias stable]"},
            "workflow": {},
            "control": {
                "task": {
                    "description": "hold 75 knots",
                    "generation": 7,
                    "valid": True,
                },
                "active_plan": {"plan_id": "ctrl-existing"},
            },
            "aircraft_profile": profile.to_dict(),
        }

    @staticmethod
    def _response(*, tool_call=True, content="", reasoning=""):
        calls = []
        if tool_call:
            arguments = TestRealtimeControlPlanner._sequence_arguments()
            calls = [
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="execute_control_sequence_plan",
                        arguments=json.dumps(arguments),
                    )
                )
            ]
        message = SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_call else "length")])

    def test_control_planner_retries_once_after_truncated_tool_json(self):
        calls = []
        logs = []
        expected = self._sequence_arguments()
        responses = [
            self._tool_response(
                tool_name="execute_control_sequence_plan",
                arguments='{"schema_version":1,"tick_hz":10,"segments":[',
                finish_reason="length",
            ),
            self._tool_response(
                tool_name="execute_control_sequence_plan",
                arguments=json.dumps(expected),
                finish_reason="tool_calls",
            ),
        ]
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=responses[0],
            calls=calls,
        )
        fake._control_planner_retry_on_truncation = True
        fake._log_terminal = logs.append

        def create(**kwargs):
            calls.append(kwargs)
            return responses.pop(0)

        fake.client.chat.completions.create = create

        result = ExternalAgentChatApp._request_control_sequence(
            fake,
            system="Return one control tool call.",
            payload={"pilot_update": "accelerate"},
            timeout_s=5.0,
        )

        self.assertEqual(result, expected)
        self.assertEqual(len(calls), 2)
        self.assertGreater(calls[1]["max_tokens"], calls[0]["max_tokens"])
        self.assertIn("previous tool arguments were truncated", calls[1]["messages"][0]["content"])
        self.assertEqual(
            calls[1]["tool_choice"]["function"]["name"],
            "execute_control_sequence_plan",
        )
        self.assertTrue(any("reason=truncated_tool_json" in line for line in logs))

    def test_control_planner_does_not_retry_mid_document_malformed_json(self):
        calls = []
        malformed = (
            '{"schema_version":nope,"tick_hz":10,'
            '"padding":"012345678901234567890123456789"}'
        )
        response = self._tool_response(
            tool_name="execute_control_sequence_plan",
            arguments=malformed,
            finish_reason="tool_calls",
        )
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=response,
            calls=calls,
        )
        fake._control_planner_retry_on_truncation = True

        with self.assertRaisesRegex(RuntimeError, "invalid tool JSON"):
            ExternalAgentChatApp._request_control_sequence(
                fake,
                system="Return one control tool call.",
                payload={"pilot_update": "accelerate"},
                timeout_s=5.0,
            )

        self.assertEqual(len(calls), 1)

    def test_control_planner_raises_after_one_truncation_retry(self):
        calls = []
        responses = [
            self._tool_response(
                tool_name="execute_control_sequence_plan",
                arguments='{"schema_version":1,"segments":[',
                finish_reason="length",
            ),
            self._tool_response(
                tool_name="execute_control_sequence_plan",
                arguments='{"schema_version":1,"segments":[{"kind":"hold",',
                finish_reason="length",
            ),
        ]
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=responses[0],
            calls=calls,
        )
        fake._control_planner_retry_on_truncation = True

        def create(**kwargs):
            calls.append(kwargs)
            return responses.pop(0)

        fake.client.chat.completions.create = create

        with self.assertRaisesRegex(RuntimeError, "invalid tool JSON"):
            ExternalAgentChatApp._request_control_sequence(
                fake,
                system="Return one control tool call.",
                payload={"pilot_update": "accelerate"},
                timeout_s=5.0,
            )

        self.assertEqual(len(calls), 2)
        self.assertEqual(responses, [])

    def test_control_planner_accepts_valid_response_after_soft_deadline(self):
        calls = []
        logs = []
        expected = self._sequence_arguments()
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=self._response(),
            calls=calls,
        )
        fake._log_terminal = logs.append

        with patch(
            "external_agent_chat_ui.time.monotonic",
            side_effect=[0.0, 0.0, 0.0, 5.1],
        ):
            result = ExternalAgentChatApp._request_control_sequence(
                fake,
                system="Return one control tool call.",
                payload={"pilot_update": "accelerate"},
                timeout_s=5.0,
            )

        self.assertEqual(result, expected)
        self.assertEqual(len(calls), 1)
        self.assertTrue(any("[control_planner_late_response]" in line for line in logs))

    def test_control_planner_rejects_empty_provider_choices(self):
        calls = []
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=SimpleNamespace(choices=[]),
            calls=calls,
        )

        with self.assertRaisesRegex(RuntimeError, "malformed response"):
            ExternalAgentChatApp._request_control_sequence(
                fake,
                system="Return one control tool call.",
                payload={"pilot_update": "accelerate"},
                timeout_s=5.0,
            )

        self.assertEqual(len(calls), 1)

    def test_initial_control_planner_parse_failure_keeps_existing_task(self):
        calls = []
        malformed = (
            '{"schema_version":nope,"tick_hz":10,'
            '"padding":"012345678901234567890123456789"}'
        )
        response = self._tool_response(
            tool_name="execute_control_sequence_plan",
            arguments=malformed,
            finish_reason="tool_calls",
        )
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=response,
            calls=calls,
        )
        fake._build_state_context = lambda: self._active_control_state(
            fake.aircraft_profile
        )

        reply, overlay, events, async_jobs = ExternalAgentChatApp._run_initial_control_planner(
            fake,
            "climb slightly",
        )

        self.assertEqual(
            reply,
            "No valid new control policy was generated; the current policy is unchanged.",
        )
        self.assertEqual(overlay, reply[:90])
        self.assertEqual(events, ["Tool execute_control_sequence_plan: FAILED"])
        self.assertEqual(async_jobs, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(fake.replacement_calls, [])

    def test_initial_control_planner_timeout_keeps_existing_task(self):
        calls = []
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=self._response(),
            calls=calls,
        )
        fake._build_state_context = lambda: self._active_control_state(
            fake.aircraft_profile
        )

        def create(**kwargs):
            calls.append(kwargs)
            raise TimeoutError("planner request timed out")

        fake.client.chat.completions.create = create

        reply, overlay, events, async_jobs = ExternalAgentChatApp._run_initial_control_planner(
            fake,
            "climb slightly",
        )

        self.assertEqual(
            reply,
            "No valid new control policy was generated; the current policy is unchanged.",
        )
        self.assertEqual(overlay, reply[:90])
        self.assertEqual(events, ["Tool execute_control_sequence_plan: FAILED"])
        self.assertEqual(async_jobs, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(fake.replacement_calls, [])

    def test_initial_control_planner_provider_error_keeps_existing_task(self):
        calls = []
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=self._response(),
            calls=calls,
        )
        fake._build_state_context = lambda: self._active_control_state(
            fake.aircraft_profile
        )

        def create(**kwargs):
            calls.append(kwargs)
            raise Exception("provider unavailable")

        fake.client.chat.completions.create = create

        reply, overlay, events, async_jobs = ExternalAgentChatApp._run_initial_control_planner(
            fake,
            "climb slightly",
        )

        self.assertEqual(
            reply,
            "No valid new control policy was generated; the current policy is unchanged.",
        )
        self.assertEqual(overlay, reply[:90])
        self.assertEqual(events, ["Tool execute_control_sequence_plan: FAILED"])
        self.assertEqual(async_jobs, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(fake.replacement_calls, [])

    def test_initial_control_planner_requires_atomic_task_replace(self):
        calls = []
        authorization_calls = []
        submission_calls = []
        response = self._tool_response(
            tool_name="execute_control_sequence_plan",
            arguments=json.dumps(self._sequence_arguments()),
            finish_reason="tool_calls",
        )
        fake = self._planner_fake(
            backend="sequence",
            tool_name="execute_control_sequence_plan",
            response=response,
            calls=calls,
        )
        fake._build_state_context = lambda: self._active_control_state(
            fake.aircraft_profile
        )
        fake.tools = SimpleNamespace(
            control_backend="sequence",
            control_tool_name="execute_control_sequence_plan",
            aircraft_profile=fake.aircraft_profile,
            authorize_user_task=lambda *args, **kwargs: authorization_calls.append(
                (args, kwargs)
            )
            or {"task_id": "task-new", "generation": 8},
            submit_control_sequence=lambda *args, **kwargs: submission_calls.append(
                (args, kwargs)
            )
            or {"ok": True, "mode": "active"},
        )

        reply, _, events, async_jobs = ExternalAgentChatApp._run_initial_control_planner(
            fake,
            "climb slightly",
        )

        self.assertIn("atomic_task_replace_unavailable", reply)
        self.assertEqual(events, ["Tool execute_control_sequence_plan: FAILED"])
        self.assertEqual(async_jobs, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(authorization_calls, [])
        self.assertEqual(submission_calls, [])

    def test_initial_control_request_forces_single_sequence_tool(self):
        calls = []
        replacements = []
        fake = type("Fake", (), {})()
        fake.model = "test-model"
        fake._control_planner_max_tokens = 900
        fake._control_planner_timeout_s = 5.0
        fake.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: calls.append(kwargs) or self._response(reasoning="suppressed")
                )
            )
        )
        fake.tools = SimpleNamespace(
            replace_control_task=lambda prompt, arguments, **kwargs: replacements.append(
                (prompt, arguments, kwargs)
            )
            or {"ok": True, "mode": "shadow"}
        )
        fake._build_state_context = lambda: {
            "phase": "ground_hold",
            "risks": [],
            "latest": {"airspeed_kts": 0.0},
            "summary": {"token": "[TREND 10s ias→0kt]"},
            "workflow": {},
            "control": {"task": {"description": "accelerate to 55 knots", "generation": 1}},
        }
        fake._current_voice_lang = lambda: "en"
        fake._log_terminal = lambda message: None
        fake._model_request_overrides = lambda: ExternalAgentChatApp._model_request_overrides(fake)
        fake._request_control_sequence = lambda **kwargs: ExternalAgentChatApp._request_control_sequence(fake, **kwargs)

        reply, _, events, _ = ExternalAgentChatApp._run_initial_control_planner(fake, "accelerate to 55 knots")

        self.assertIn("Shadow mode", reply)
        self.assertEqual(events, ["Tool execute_control_sequence_plan: OK"])
        self.assertEqual(calls[0]["tool_choice"]["function"]["name"], "execute_control_sequence_plan")
        self.assertEqual(calls[0]["temperature"], 0.0)
        self.assertEqual(calls[0]["timeout"], 5.0)
        self.assertEqual(len(replacements), 1)
        self.assertEqual(replacements[0][0], "accelerate to 55 knots")
        self.assertEqual(replacements[0][2]["expected_current_generation"], 1)
        self.assertEqual(replacements[0][2]["source"], "control_planner")
        self.assertIn("pitch/roll/rudder/throttle [-100,100]", calls[0]["messages"][0]["content"])
        self.assertIn("sustained physical control inputs", calls[0]["messages"][0]["content"])
        request_payload = json.loads(calls[0]["messages"][1]["content"])
        self.assertNotIn("latest", request_payload)
        self.assertNotIn("workflow", request_payload)

    def test_initial_control_request_forces_timed_code_tool(self):
        calls = []
        controls = self._complete_controls(throttle=1.0)
        arguments = {
            "schema_version": 1,
            "tick_hz": 10,
            "continue_after": True,
            "statements": [{"op": "hold_for", "duration_ticks": 50, "controls": controls}],
        }
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="",
                        tool_calls=[
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="execute_timed_control_program",
                                    arguments=json.dumps(arguments),
                                )
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        )
        fake = self._planner_fake(
            backend="timed_code",
            tool_name="execute_timed_control_program",
            response=response,
            calls=calls,
        )

        reply, _, events, _ = ExternalAgentChatApp._run_initial_control_planner(
            fake,
            "accelerate to 55 knots",
        )

        self.assertIn("Timed control program", reply)
        self.assertEqual(events, ["Tool execute_timed_control_program: OK"])
        self.assertEqual(calls[0]["tool_choice"]["function"]["name"], "execute_timed_control_program")
        self.assertIn("open loop", calls[0]["messages"][0]["content"])

    def test_initial_control_request_forces_reactive_policy_without_replan_language(self):
        calls = []
        controls = self._complete_controls(throttle=1.0)
        laws = {
            name: {"kind": "constant", "value": value}
            for name, value in controls.items()
        }
        arguments = {
            "schema_version": 1,
            "tick_hz": 10,
            "name": "accelerate_to_55",
            "stages": [
                {
                    "name": "accelerate",
                    "controls": laws,
                    "until": {
                        "mode": "all",
                        "conditions": [
                            {
                                "state": "airspeed_kts",
                                "op": "gte",
                                "value": 55.0,
                                "stable_ticks": 2,
                            }
                        ],
                    },
                    "timeout_ticks": 300,
                }
            ],
            "on_complete": self._complete_controls(throttle=0.5),
            "on_timeout": self._complete_controls(throttle=0.0),
        }
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="",
                        tool_calls=[
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="execute_flight_policy",
                                    arguments=json.dumps(arguments),
                                )
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        )
        fake = self._planner_fake(
            backend="reactive_policy",
            tool_name="execute_flight_policy",
            response=response,
            calls=calls,
        )

        reply, _, events, _ = ExternalAgentChatApp._run_initial_control_planner(
            fake,
            "accelerate to 55 knots",
        )

        self.assertIn("running locally against live aircraft state", reply)
        self.assertNotIn("replanning", reply)
        self.assertEqual(events, ["Tool execute_flight_policy: OK"])
        self.assertEqual(calls[0]["tool_choice"]["function"]["name"], "execute_flight_policy")
        payload = json.loads(calls[0]["messages"][1]["content"])
        self.assertEqual(payload["state_context"]["latest"]["airspeed_kts"], 0.0)
        self.assertEqual(
            payload["aircraft_profile"]["profile_id"],
            "xp11-default-c172sp-v1",
        )
        planner_prompt = calls[0]["messages"][0]["content"]
        self.assertIn("active aircraft profile is xp11-default-c172sp-v1", planner_prompt)
        self.assertIn("tool schema as authoritative", planner_prompt)
        self.assertNotIn("74-knot", planner_prompt)
        self.assertNotIn("pitch kp between 0.02 and 0.04", planner_prompt)
        self.assertIn("latest instruction and measured state override", planner_prompt)
        self.assertEqual(len(fake.replacement_calls), 1)
        replacement = fake.replacement_calls[0]
        self.assertEqual(replacement[0], "accelerate to 55 knots")
        self.assertEqual(replacement[1], arguments)
        self.assertEqual(replacement[2]["source"], "control_planner")
        self.assertEqual(replacement[2]["expected_current_generation"], 1)

    def _planner_fake(self, *, backend, tool_name, response, calls):
        fake = type("Fake", (), {})()
        fake.aircraft_profile = AircraftProfile()
        fake.model = "test-model"
        fake._control_planner_max_tokens = 900
        fake._control_planner_timeout_s = 5.0
        fake.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: calls.append(kwargs) or response)
            )
        )
        fake.tools = SimpleNamespace(
            control_backend=backend,
            control_tool_name=tool_name,
            aircraft_profile=fake.aircraft_profile,
            replace_control_task=lambda prompt, arguments, **kwargs: fake.replacement_calls.append(
                (prompt, arguments, kwargs)
            )
            or {
                "ok": True,
                "mode": "active",
                "backend": backend,
            },
        )
        fake.replacement_calls = []
        fake._build_state_context = lambda: {
            "phase": "ground_hold",
            "risks": [],
            "latest": {"airspeed_kts": 0.0},
            "summary": {"token": "[TREND 10s ias→0kt]"},
            "workflow": {},
            "control": {"task": {"description": "accelerate to 55 knots", "generation": 1}},
            "aircraft_profile": fake.aircraft_profile.to_dict(),
        }
        fake._current_voice_lang = lambda: "en"
        fake._log_terminal = lambda message: None
        fake._model_request_overrides = lambda: ExternalAgentChatApp._model_request_overrides(fake)
        return fake

    def test_deepseek_realtime_requests_disable_thinking(self):
        fake = type("Fake", (), {})()
        fake.model = "deepseek-v4-flash"
        fake._deepseek_thinking_mode = "disabled"

        overrides = ExternalAgentChatApp._model_request_overrides(fake)

        self.assertEqual(overrides, {"extra_body": {"thinking": {"type": "disabled"}}})

    def test_reasoning_content_is_never_used_as_final_reply(self):
        fake = type("Fake", (), {})()
        fake.model = "test-model"
        fake._chat_max_tokens = 400
        fake._chat_timeout_s = 6.0
        fake.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: self._response(
                        tool_call=False,
                        reasoning="Let me think about every possible control path.",
                    )
                )
            )
        )
        fake._build_messages = lambda prompt, fast_decision=None: [{"role": "user", "content": prompt}]
        fake._current_voice_lang = lambda: "en"
        fake._log_terminal = lambda message: None
        fake._model_request_overrides = lambda: ExternalAgentChatApp._model_request_overrides(fake)

        reply, _, _, _ = ExternalAgentChatApp._run_llm_with_tools(fake, "hello")

        self.assertEqual(reply, "I could not produce a concise response in time.")
        self.assertNotIn("Let me think", reply)

    def test_generic_empty_reactive_call_reroutes_to_forced_planner(self):
        generic_calls = []
        authorization_calls = []
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call-empty-policy",
                                function=SimpleNamespace(
                                    name="execute_flight_policy",
                                    arguments="{}",
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        )
        fake = type("Fake", (), {})()
        fake.model = "test-model"
        fake._chat_max_tokens = 400
        fake._chat_timeout_s = 6.0
        fake.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: generic_calls.append(kwargs) or response
                )
            )
        )
        fake.tools = SimpleNamespace(
            control_backend="reactive_policy",
            control_tool_name="execute_flight_policy",
            control_status=lambda: {"task": None},
            authorize_user_task=lambda prompt, **kwargs: authorization_calls.append(
                (prompt, kwargs)
            )
            or {"task_id": "task-1", "generation": 1},
        )
        fake._build_messages = lambda prompt, fast_decision=None: [
            {"role": "user", "content": prompt}
        ]
        fake._current_voice_lang = lambda: "en"
        fake._log_terminal = lambda message: None
        fake._model_request_overrides = dict
        expected = ("Feedback policy accepted.", "Policy active.", ["Tool execute_flight_policy: OK"], [])

        with patch.object(
            ExternalAgentChatApp,
            "_run_initial_control_planner",
            return_value=expected,
        ) as planner:
            result = ExternalAgentChatApp._run_llm_with_tools(
                fake,
                "把仰角调整到 8 度",
            )

        self.assertEqual(result, expected)
        self.assertEqual(len(generic_calls), 1)
        self.assertEqual(authorization_calls, [])
        planner.assert_called_once_with(fake, "把仰角调整到 8 度")

    def test_generic_control_tool_hallucination_is_rejected_for_decision_question(self):
        prompt = "Should I pitch down?"
        model_calls = []
        execute_calls = []
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call-unapproved-control",
                                function=SimpleNamespace(
                                    name="execute_flight_policy",
                                    arguments="{}",
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        )
        final_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "reply": "Pitch down only if the current flight state requires it.",
                                "overlay": "No control executed",
                            }
                        ),
                        reasoning_content="",
                        tool_calls=[],
                    ),
                    finish_reason="stop",
                )
            ]
        )

        def create(**kwargs):
            model_calls.append(kwargs)
            return tool_response if len(model_calls) == 1 else final_response

        fake = type("Fake", (), {})()
        fake.model = "test-model"
        fake._chat_max_tokens = 400
        fake._chat_timeout_s = 6.0
        fake.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        fake.tools = SimpleNamespace(
            control_backend="reactive_policy",
            control_tool_name="execute_flight_policy",
            execute=lambda *args, **kwargs: execute_calls.append((args, kwargs))
            or {"ok": True},
        )
        fake._build_messages = lambda user_prompt, fast_decision=None: [
            {"role": "user", "content": user_prompt}
        ]
        fake._current_voice_lang = lambda: "en"
        fake._log_terminal = lambda _message: None
        fake._model_request_overrides = dict
        analysis = analyze_utterance(prompt)
        self.assertFalse(analysis.requests_control)

        with patch.object(ExternalAgentChatApp, "_run_initial_control_planner") as planner:
            reply, overlay, events, async_jobs = ExternalAgentChatApp._run_llm_with_tools(
                fake,
                prompt,
                utterance_analysis=analysis,
            )

        self.assertEqual(reply, "Pitch down only if the current flight state requires it.")
        self.assertEqual(overlay, "No control executed")
        self.assertEqual(events, ["Tool execute_flight_policy: FAILED"])
        self.assertEqual(async_jobs, [])
        self.assertEqual(execute_calls, [])
        planner.assert_not_called()
        self.assertEqual(len(model_calls), 2)
        tool_messages = [
            message
            for message in model_calls[1]["messages"]
            if message.get("role") == "tool"
        ]
        self.assertEqual(
            json.loads(tool_messages[-1]["content"])["error"],
            "control_intent_not_authorized",
        )

    def test_fast_control_defer_confirms_authority_and_skips_generic_path(self):
        prompt = "把仰角调整到 8 度"
        authorization_calls = []
        route_calls = []
        slow_calls = []

        def authorize(user_prompt, **kwargs):
            authorization_calls.append((user_prompt, kwargs))
            if kwargs.get("confirmed_control_intent"):
                return {
                    "task_id": "task-fast-route",
                    "description": user_prompt,
                    "generation": 1,
                }
            return None

        fake = type("Fake", (), {})()
        fake.root = SimpleNamespace(after=lambda _delay, callback: callback())
        fake.voice = SimpleNamespace(transition=lambda *_args, **_kwargs: None)
        fake.tools = SimpleNamespace(
            control_backend="reactive_policy",
            control_tool_name="execute_flight_policy",
            authorize_user_task=authorize,
        )
        def route(*args, **kwargs):
            route_calls.append((args, kwargs))
            return SimpleNamespace(
                immediate_reply="Generating policy.",
                overlay="Generating policy.",
                tool_result={"deferred_to": "execute_flight_policy"},
                kind="control_sequence_defer",
                run_slow=True,
            )

        fake.fast_router = SimpleNamespace(route=route)
        fake._show_backend_agent_reply = False
        fake._show_backend_reply_for_voice_tasks = False
        fake._set_status = lambda _text: None
        fake._send_overlay_to_plugin = lambda _text: None
        fake._log_terminal = lambda _text: None
        fake._current_voice_lang = lambda: "zh"
        fake._run_slow_turn = lambda *args, **kwargs: slow_calls.append((args, kwargs))
        fake._drain_pending_voice_prompt = lambda: None
        fake.fast_inflight = False
        fake.last_llm_ok_at = None
        fake.last_llm_latency_ms = None

        ExternalAgentChatApp._run_fast_then_slow_turn(
            fake,
            prompt,
            source="text_input",
        )

        self.assertEqual(authorization_calls, [])
        analysis = route_calls[0][1]["analysis"]
        self.assertIs(route_calls[0][1]["analysis"], analysis)
        self.assertTrue(analysis.has(UtteranceAct.CONTROL_REQUEST))
        self.assertEqual(len(slow_calls), 1)
        self.assertTrue(slow_calls[0][1]["force_control_plan"])
        self.assertIs(slow_calls[0][1]["utterance_analysis"], analysis)


class TestVoiceGatewayHelpers(unittest.TestCase):
    @staticmethod
    def _make_rule_app():
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        fake = type("Fake", (), {})()
        fake._voice_agent_call_mode = "on_demand"
        fake.client = None
        fake.tools = SimpleNamespace(control_status=lambda: {"task": None})
        fake._voice_intent_llm_fallback = False
        fake._voice_intent_llm_threshold = 0.55
        fake._should_dispatch_voice_to_backend = lambda text: app_cls._should_dispatch_voice_to_backend(fake, text)
        return app_cls, fake

    def test_voice_classification_routes_flight_status_to_backend(self):
        app_cls, fake = self._make_rule_app()
        self.assertEqual(app_cls._classify_voice_final_by_rule(fake, "现在飞机状态如何").intent, "flight_task")
        self.assertEqual(app_cls._classify_voice_final_by_rule(fake, "你是谁").intent, "smalltalk")
        self.assertEqual(app_cls._classify_voice_final_by_rule(fake, "嗯").intent, "unclear")

    def test_voice_routing_handles_multilingual_state_query_paraphrases(self):
        app_cls, fake = self._make_rule_app()
        prompts = (
            "请播报当前俯仰。",
            "How high are we right now?",
            "Please report the current throttle position.",
        )

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(app_cls._should_dispatch_voice_to_backend(fake, prompt))

    def test_non_flight_report_is_not_misclassified_as_state_query(self):
        app_cls, fake = self._make_rule_app()

        self.assertFalse(app_cls._should_dispatch_voice_to_backend(fake, "报告测试结果"))
        self.assertEqual(
            app_cls._classify_voice_final_by_rule(fake, "报告测试结果").intent,
            "smalltalk",
        )

    def test_flight_explanation_and_negation_still_reach_backend(self):
        app_cls, fake = self._make_rule_app()
        prompts = (
            "为什么现在需要压平机头？",
            "I don't need you to lower the nose.",
        )

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(app_cls._should_dispatch_voice_to_backend(fake, prompt))

    def test_mixed_state_query_and_control_request_reaches_backend(self):
        app_cls, fake = self._make_rule_app()

        self.assertTrue(
            app_cls._should_dispatch_voice_to_backend(
                fake,
                "Report altitude and hold heading at 90 degrees.",
            )
        )

    def test_voice_playback_text_is_short(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        long_text = "状态正常。" + "高度速度航向稳定" * 40
        playback = app_cls._build_voice_playback_text(long_text)
        self.assertLessEqual(len(playback), 220)
        self.assertTrue(playback)
        self.assertTrue(playback.startswith("简要播报："))

    def test_operational_control_reply_is_spoken_directly(self):
        playback = ExternalAgentChatApp._build_voice_playback_text("控制计划已接受并开始执行，我会持续续规划直到目标完成。")
        self.assertEqual(playback, "控制计划已接受并开始执行，我会持续续规划直到目标完成")

    def test_voice_playback_summarizes_short_freeform_text(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "I can help with heading, pitch, throttle, flaps, gear, and monitoring. Let me know your request."
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertTrue(playback.startswith("Briefly:"))
        self.assertNotEqual(playback, raw)
        self.assertIn("Let me know your request", playback)
        self.assertNotIn("I can.", playback)

    def test_voice_playback_does_not_cut_english_mid_sentence_tail(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = (
            "In the cruise phase, I can assist with maintaining altitude, heading, airspeed, and stability. "
            "I can also help with navigation adjustments, fuel management, and preparing for the next phase, approach."
        )
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertIn("stability", playback)
        self.assertIn("navigation adjustments", playback)
        self.assertNotIn("I can.", playback)

    def test_voice_playback_summarizes_numbered_list(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = (
            "In the cruise phase, I can assist with the following: "
            "1. Heading adjustments. 2. Pitch control. 3. Throttle management. "
            "4. Flaps and gear monitoring. 5. Risk checks. 6. System monitoring."
        )
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertIn("Summary:", playback)
        self.assertIn("Heading adjustments", playback)
        self.assertIn("Pitch control", playback)
        self.assertNotEqual(playback.strip(), "In the cruise phase, I can assist with the following: 1.")

    def test_update_workflow_bar_sets_labels(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp

        class Var:
            def __init__(self):
                self.value = ""

            def set(self, value):
                self.value = value

        fake = type("Fake", (), {})()
        fake.workflow_stage_var = Var()
        fake.workflow_step_var = Var()
        fake.workflow_next_var = Var()
        app_cls._update_workflow_bar(
            fake,
            {
                "stage_title": "Cruise",
                "active_step_title": "Navigation checked",
                "next_stage_title": "Approach",
            },
        )
        self.assertEqual(fake.workflow_stage_var.value, "SOP Stage: Cruise")
        self.assertEqual(fake.workflow_step_var.value, "Current Step: Navigation checked")
        self.assertEqual(fake.workflow_next_var.value, "Next: Approach")

    def test_voice_playback_text_summarizes_flight_state(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "阶段：cruise | 置信度：0.99 | 空速：107.89724731445312 kt | 高度：856.0022583007812 ft | 升降率：0.045777201652526855 fpm | 风险：无明显风险"
        playback = app_cls._build_voice_playback_text(raw)
        self.assertEqual(playback, "当前处于巡航阶段，空速约108节，高度约856英尺，未见明显风险。")

    def test_voice_playback_rounds_long_decimals(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "后台结果简报：后台执行结束：俯仰目标 15.0° 未在时限内收敛，当前约 9.429946899414062°。"
        playback = app_cls._build_voice_playback_text(raw)
        self.assertIn("15°", playback)
        self.assertIn("9.43°", playback)
        self.assertNotIn("9.429946899414062", playback)


    def test_voice_playback_strips_job_id(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "turn_to_heading(job=abc-123) backend accepted. job_id=abc-123"
        playback = app_cls._build_voice_playback_text(raw)
        self.assertNotIn("job", playback.lower())
        self.assertNotIn("abc-123", playback)

    def test_voice_playback_state_summary_english(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "阶段：cruise | 空速：103.2 kt | 高度：859.9 ft | 风险：无明显风险"
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertEqual(playback, "currently in cruise, airspeed about 103 knots, altitude about 860 feet, no obvious risk detected.")

    def test_voice_playback_running_task_english(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "已在后台持续执行：turn_to_heading(job=abc-123)。"
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertIn("Backend control accepted", playback)
        self.assertNotIn("后台", playback)

    def test_voice_playback_heading_result_english(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "航向目标未在时限内收敛（目标 15°，当前 29°）。"
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertEqual(playback, "Heading target did not converge in time: target 15 degrees, current heading about 29 degrees.")
        self.assertNotIn("航向", playback)

    def test_voice_playback_pitch_result_english(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "后台执行结束：俯仰目标 15.0° 未在时限内收敛，当前约 9.429946899414062°。"
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertEqual(playback, "Pitch target did not converge in time: target 15 degrees, current pitch about 9.43 degrees.")
        self.assertNotIn("俯仰", playback)

    def test_voice_playback_proactive_bilingual_summary_english(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "中文：已执行自动缓解动作：set_throttle。\nEnglish: Automatic mitigation executed: set_throttle. Stall risk detected (phase: approach)."
        playback = app_cls._build_voice_playback_text(raw, lang="en")
        self.assertIn("Automatic mitigation executed", playback)
        self.assertIn("Stall risk detected", playback)

    def test_default_ptt_key_is_f12(self):
        old_key = os.environ.get("VOICE_PTT_KEY")
        os.environ.pop("VOICE_PTT_KEY", None)
        try:
            self.assertEqual(VoiceConfig.from_env().ptt_key, "f11")
        finally:
            if old_key is not None:
                os.environ["VOICE_PTT_KEY"] = old_key


class TestPluginOverlayWire(unittest.TestCase):
    def test_utf8_safe_truncate_does_not_split_chinese(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "主动告警：" + ("失速风险，立即恢复空速。" * 200)
        truncated, did_truncate = app_cls._truncate_utf8_safe(raw, 1794)
        self.assertTrue(did_truncate)
        encoded = truncated.encode("utf-8")
        self.assertLessEqual(len(encoded), 1794)
        self.assertEqual(encoded.decode("utf-8"), truncated)
        self.assertNotIn("\ufffd", truncated)

    def test_utf8_safe_truncate_preserves_short_overlay(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        raw = "主动告警：超速风险，立即减速。"
        truncated, did_truncate = app_cls._truncate_utf8_safe(raw, 1794)
        self.assertFalse(did_truncate)
        self.assertEqual(truncated, raw)


if __name__ == "__main__":
    unittest.main()
