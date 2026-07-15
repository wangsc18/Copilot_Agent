import json
import os
import pathlib
import sys
import tempfile
import unittest
import threading
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from external_agent_chat_ui import (
    _load_dotenv,
    _load_fast_path_policy,
    AgentToolBridge,
    ExternalAgentChatApp,
    FastCommandRouter,
    parse_agent_payload,
)
from agent_core.copilot_core import ExecResult, FlightSnapshot, GuardResult
from agent_core.sop_policy import SopPolicy
from voice_agent.config import VoiceConfig


class TestExternalAgentChatUI(unittest.TestCase):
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
            self.assertIsNone(router.route("收襟翼"))
            self.assertIsNone(router.route("起落架收起"))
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


class TestVoiceGatewayHelpers(unittest.TestCase):
    def test_voice_classification_routes_flight_status_to_backend(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        fake = type("Fake", (), {})()
        fake._voice_agent_call_mode = "on_demand"
        fake.client = None
        fake._voice_intent_llm_fallback = False
        fake._voice_intent_llm_threshold = 0.55
        fake._should_dispatch_voice_to_backend = lambda text: app_cls._should_dispatch_voice_to_backend(fake, text)
        self.assertEqual(app_cls._classify_voice_final_by_rule(fake, "现在飞机状态如何").intent, "flight_task")
        self.assertEqual(app_cls._classify_voice_final_by_rule(fake, "你是谁").intent, "smalltalk")
        self.assertEqual(app_cls._classify_voice_final_by_rule(fake, "嗯").intent, "unclear")

    def test_voice_playback_text_is_short(self):
        app_cls = __import__("external_agent_chat_ui").ExternalAgentChatApp
        long_text = "状态正常。" + "高度速度航向稳定" * 40
        playback = app_cls._build_voice_playback_text(long_text)
        self.assertLessEqual(len(playback), 220)
        self.assertTrue(playback)
        self.assertTrue(playback.startswith("简要播报："))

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
