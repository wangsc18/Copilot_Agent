import os
import pathlib
import sys
import unittest
from dataclasses import dataclass, replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.agent_tools import FastCommandRouter, parse_tool_arguments_object
from agent_core.aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    AircraftProfile,
    NumericRange,
)
from agent_core.copilot_core import (
    Action,
    ActionPlan,
    ActionType,
    ControlMode,
    ExecResult,
    FlightSnapshot,
    GuardResult,
)
from agent_core.copilot_guard_executor import ActionGuard
from agent_core.sop_policy import SopPolicy
from agent_core.sop_workflow import SopWorkflowEngine
from external_agent_chat_ui import AgentToolBridge


@dataclass
class FakeSituation:
    phase: str = "ground_hold"
    confidence: float = 0.9
    evidence: list[str] = None
    risks: list[str] = None

    def __post_init__(self):
        if self.evidence is None:
            self.evidence = ["test"]
        if self.risks is None:
            self.risks = []


class StubSituationEngine:
    def __init__(self, situation=None):
        self.situation = situation

    def infer(self, latest, win10, win30):
        return self.situation or FakeSituation()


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
        return GuardResult(allowed=False, violations=["blocked_by_test_guard"])


class StubExecutor:
    def execute_direct(self, plan):
        return ExecResult(success=True, executed=[a.type.value for a in plan.actions], error=None)

    def execute(self, plan, allowed):
        if not allowed.allowed:
            return ExecResult(success=False, executed=[], error="guard_blocked")
        return ExecResult(success=True, executed=[a.type.value for a in plan.actions], error=None)


def make_snapshot() -> FlightSnapshot:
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


def complete_controls(*, throttle=0.0):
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


def control_sequence_arguments(value=10):
    return {
        "schema_version": 1,
        "tick_hz": 10,
        "duration_ticks": 50,
        "continue_after": True,
        "segments": [
            {
                "kind": "hold",
                "ticks": 50,
                "u": [value, 0, 0, 50, 0, 0, 1, 0],
            }
        ],
    }


class TestAgentToolBridge(unittest.TestCase):
    def setUp(self):
        self._legacy_tools = os.environ.get("COPILOT_ENABLE_LEGACY_TOOLS")
        os.environ["COPILOT_ENABLE_LEGACY_TOOLS"] = "1"

    def tearDown(self):
        if self._legacy_tools is None:
            os.environ.pop("COPILOT_ENABLE_LEGACY_TOOLS", None)
        else:
            os.environ["COPILOT_ENABLE_LEGACY_TOOLS"] = self._legacy_tools

    def test_get_flight_state_success(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
            workflow_engine=SopWorkflowEngine(),
        )
        out = bridge.execute("get_flight_state", {})
        self.assertTrue(out["ok"])
        self.assertIn("state", out)
        self.assertEqual(out["state"]["phase"], "ground_hold")
        self.assertIn("workflow", out["state"])
        self.assertIn("navigation", out["state"])
        self.assertNotIn("nav1_station_id", out["state"]["latest"])
        self.assertEqual(
            out["state"]["aircraft_profile"]["profile_id"],
            "xp11-default-c172sp-v1",
        )

    def test_fast_state_query_reports_english_throttle_percentage(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(bridge).route(
            "What is the current throttle position?",
            lang="en",
        )

        self.assertIsNotNone(decision)
        self.assertEqual(decision.kind, "state_query")
        self.assertEqual(decision.immediate_reply, "Current throttle about 20 %.")

    def test_fast_state_query_reports_chinese_flaps_percentage(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(bridge).route("请播报当前襟翼位置", lang="zh")

        self.assertIsNotNone(decision)
        self.assertEqual(decision.kind, "state_query")
        self.assertEqual(decision.immediate_reply, "当前襟翼约0%。")

    def test_fast_state_query_reports_gear_down_and_up(self):
        snapshot = make_snapshot()
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snapshot),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(bridge)

        down = router.route("What is the current gear status?", lang="en")
        snapshot.gear_ratio = 0.0
        up = router.route("What is the current gear status?", lang="en")

        self.assertEqual(down.immediate_reply, "Current landing gear down.")
        self.assertEqual(up.immediate_reply, "Current landing gear up.")

    def test_fast_ils_query_reports_both_valid_axes_without_heading_confusion(self):
        snapshot = replace(
            make_snapshot(),
            hsi_source_select=0.0,
            nav1_power=1.0,
            nav1_active_frequency_10hz=11030.0,
            nav1_station_id="IABC",
            nav1_course_deg_mag=70.0,
            nav1_from_to=1.0,
            nav1_horizontal_signal=1.0,
            nav1_vertical_signal=1.0,
            nav1_glideslope_flag=0.0,
            nav1_lateral_deviation_dots=0.4,
            nav1_vertical_deviation_dots=-0.3,
        )
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snapshot),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(bridge).route(
            "请读取 ILS 航向道和下滑道状态",
            lang="zh",
        )

        self.assertEqual(decision.kind, "state_query")
        self.assertIn("CDI 0.4 点，向右修正", decision.immediate_reply)
        self.assertIn("下滑道 -0.3 点，向下修正", decision.immediate_reply)
        self.assertNotIn("飞机航向", decision.immediate_reply)

    def test_fast_invalid_ils_query_never_calls_zero_deviation_centered(self):
        snapshot = replace(
            make_snapshot(),
            hsi_source_select=0.0,
            nav1_power=1.0,
            nav1_horizontal_signal=0.0,
            nav1_vertical_signal=0.0,
            nav1_glideslope_flag=1.0,
            nav1_lateral_deviation_dots=0.0,
            nav1_vertical_deviation_dots=0.0,
        )
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snapshot),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(bridge).route(
            "Report current ILS localizer and glideslope status.",
            lang="en",
        )

        self.assertIn("CDI unavailable", decision.immediate_reply)
        self.assertIn("glideslope unavailable", decision.immediate_reply)
        self.assertNotIn("centered", decision.immediate_reply)

    def test_fast_vor_query_reports_cdi_dme_and_nav_frequency(self):
        snapshot = replace(
            make_snapshot(),
            hsi_source_select=0.0,
            nav1_power=1.0,
            nav1_active_frequency_10hz=11390.0,
            nav1_course_deg_mag=270.0,
            nav1_bearing_deg_mag=295.0,
            nav1_from_to=1.0,
            nav1_horizontal_signal=1.0,
            nav1_lateral_deviation_dots=-0.7,
            nav1_has_dme=1.0,
            nav1_dme_distance_nm=12.3,
        )
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snapshot),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )

        decision = FastCommandRouter(bridge).route(
            "Report the current VOR CDI and DME.",
            lang="en",
        )

        self.assertIn("113.90 MHz", decision.immediate_reply)
        self.assertIn("magnetic bearing 295 degrees", decision.immediate_reply)
        self.assertIn("fly left", decision.immediate_reply)
        self.assertIn("DME 12.3 NM", decision.immediate_reply)

    def test_fast_adf_and_gps_queries_use_correct_instruments(self):
        snapshot = replace(
            make_snapshot(),
            adf1_power=2.0,
            adf1_active_frequency_khz=350.0,
            adf1_station_id="CH",
            adf1_relative_bearing_deg=45.0,
            hsi_source_select=2.0,
            gps1_power=1.0,
            gps1_station_id="RW07R",
            gps1_bearing_deg_mag=72.0,
            gps1_from_to=1.0,
            gps1_lateral_deviation_dots=-0.3,
            gps1_has_vertical_guidance=1.0,
            gps1_vertical_deviation_dots=0.2,
            gps1_has_dme=1.0,
            gps1_distance_nm=5.5,
        )
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snapshot),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        router = FastCommandRouter(bridge)

        adf = router.route("请读取 ADF 频率和 NDB 方位", lang="zh")
        gps = router.route("Report current GPS CDI and DME.", lang="en")
        source = router.route("当前导航源是什么", lang="zh")

        self.assertIn("350.00 kHz", adf.immediate_reply)
        self.assertIn("相对方位 45 度", adf.immediate_reply)
        self.assertIn("GPS RW07R", gps.immediate_reply)
        self.assertIn("magnetic bearing 72 degrees", gps.immediate_reply)
        self.assertIn("fly left", gps.immediate_reply)
        self.assertIn("distance 5.5 NM", gps.immediate_reply)
        self.assertEqual(source.immediate_reply, "当前 HSI 导航源为 GPS1。")

    def test_public_tool_schema_only_exposes_state_and_control_sequence(self):
        names = [item["function"]["name"] for item in AgentToolBridge.tool_schemas(include_legacy=True)]
        self.assertEqual(names, ["get_flight_state", "execute_control_sequence_plan"])

    def test_tool_argument_parser_only_tolerates_one_known_provider_suffix(self):
        self.assertEqual(parse_tool_arguments_object('{"value": 1}'), {"value": 1})
        self.assertEqual(parse_tool_arguments_object('{"value": 1}\''), {"value": 1})
        self.assertEqual(parse_tool_arguments_object('{"value": 1}"'), {"value": 1})
        self.assertEqual(parse_tool_arguments_object('{"value": 1}}'), {"value": 1})
        for invalid in ('{"value": 1} trailing', '{"value": 1}{}', '{"value": 1}}}', '[1, 2]'):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                parse_tool_arguments_object(invalid)

    def test_control_sequence_requires_task_then_is_accepted(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        arguments = {
            "schema_version": 1,
            "tick_hz": 10,
            "duration_ticks": 50,
            "continue_after": True,
            "segments": [{"kind": "hold", "ticks": 50, "u": [0, 0, 0, 50, 0, 0, 1, 0]}],
        }
        self.assertEqual(bridge.execute("execute_control_sequence_plan", arguments)["error"], "task_not_authorized")
        self.assertIsNotNone(bridge.authorize_user_task("climb to 5000 feet"))
        result = bridge.execute("execute_control_sequence_plan", arguments)
        self.assertTrue(result["ok"])
        self.assertEqual(result["disposition"], "active")

    def test_invalid_control_sequence_returns_structured_rejection(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        bridge.authorize_user_task("set throttle to full power")
        result = bridge.submit_control_sequence(
            {
                "schema_version": 1,
                "tick_hz": 10,
                "duration_ticks": 50,
                "continue_after": True,
                "segments": [{"kind": "hold", "ticks": 50, "u": [101, 0, 0, 100, 0, 0, 1, 0]}],
            }
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "invalid_control_plan")
        self.assertIn("item 0 outside [-100,100]", result["detail"])

    def test_invalid_replacement_candidate_preserves_current_task_and_plan(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        authorization = bridge.authorize_user_task("hold the current climb")
        accepted = bridge.submit_control_artifact(
            control_sequence_arguments(10),
            expected_task_generation=authorization["generation"],
        )
        before = bridge.control_status()

        result = bridge.replace_control_task(
            "level off now",
            control_sequence_arguments(101),
            expected_current_generation=authorization["generation"],
        )

        after = bridge.control_status()
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "invalid_control_plan")
        self.assertEqual(after["task"]["task_id"], before["task"]["task_id"])
        self.assertEqual(after["task"]["generation"], before["task"]["generation"])
        self.assertEqual(after["active_plan"]["plan_id"], accepted["plan_id"])

    def test_valid_replacement_atomically_updates_task_and_plan(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        first = bridge.authorize_user_task("hold the current climb")
        accepted = bridge.submit_control_artifact(
            control_sequence_arguments(10),
            expected_task_generation=first["generation"],
        )

        result = bridge.replace_control_task(
            "level off now",
            control_sequence_arguments(20),
            expected_current_generation=first["generation"],
        )

        status = bridge.control_status()
        self.assertTrue(result["ok"])
        self.assertEqual(result["disposition"], "replaced")
        self.assertEqual(result["task_generation"], first["generation"] + 1)
        self.assertEqual(status["task"]["task_id"], result["task_id"])
        self.assertEqual(status["task"]["description"], "level off now")
        self.assertEqual(status["task"]["previous_description"], "hold the current climb")
        self.assertEqual(status["task"]["previous_plan"]["plan_id"], accepted["plan_id"])
        self.assertEqual(status["active_plan"]["plan_id"], result["plan_id"])
        self.assertEqual(status["active_plan"]["segments"][0]["u"][0], 20)

    def test_stale_replacement_generation_has_no_side_effects(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        authorization = bridge.authorize_user_task("hold the current climb")
        accepted = bridge.submit_control_artifact(
            control_sequence_arguments(10),
            expected_task_generation=authorization["generation"],
        )
        before = bridge.control_status()

        result = bridge.replace_control_task(
            "level off now",
            control_sequence_arguments(20),
            expected_current_generation=authorization["generation"] + 1,
        )

        after = bridge.control_status()
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "stale_task_generation")
        self.assertEqual(after["task"]["task_id"], before["task"]["task_id"])
        self.assertEqual(after["task"]["generation"], before["task"]["generation"])
        self.assertEqual(after["active_plan"]["plan_id"], accepted["plan_id"])

    def test_tool_schema_selects_exactly_one_backend_control_tool(self):
        cases = {
            "sequence": "execute_control_sequence_plan",
            "timed_code": "execute_timed_control_program",
            "reactive_policy": "execute_flight_policy",
        }
        for backend, expected in cases.items():
            with self.subTest(backend=backend):
                names = [
                    item["function"]["name"]
                    for item in AgentToolBridge.tool_schemas(control_backend=backend)
                ]
                self.assertEqual(names, ["get_flight_state", expected])

    def test_reactive_profile_is_shared_by_schema_parser_and_runtime(self):
        output_limits = dict(DEFAULT_REACTIVE_POLICY_TUNING.axis_output_limits)
        output_limits["set_pitch_cmd"] = NumericRange(-0.05, 0.05)
        tuning = replace(
            DEFAULT_REACTIVE_POLICY_TUNING,
            tuning_id="bridge-profile-reactive-v1",
            axis_output_limits=output_limits,
        )
        profile = replace(
            AircraftProfile(),
            profile_id="bridge-profile-v1",
            reactive_policy=tuning,
        )
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
            control_backend="reactive_policy",
            aircraft_profile=profile,
        )
        schema = AgentToolBridge.tool_schemas(
            control_backend="reactive_policy",
            reactive_tuning=tuning,
        )[1]
        self.assertIn(
            tuning.tuning_id,
            schema["function"]["description"],
        )
        self.assertEqual(
            bridge.control_status()["reactive_tuning_id"],
            tuning.tuning_id,
        )
        bridge.authorize_user_task("climb")
        controls = {
            name: {"kind": "constant", "value": value}
            for name, value in complete_controls(throttle=0.5).items()
        }
        controls["set_pitch_cmd"]["value"] = 0.1
        result = bridge.submit_flight_policy(
            {
                "schema_version": 1,
                "tick_hz": 10,
                "name": "profile_limit_probe",
                "stages": [
                    {
                        "name": "probe",
                        "controls": controls,
                        "duration_ticks": 10,
                    }
                ],
                "on_complete": complete_controls(throttle=0.5),
                "on_timeout": complete_controls(throttle=0.0),
            }
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "invalid_flight_policy")
        self.assertIn(tuning.tuning_id, result["detail"])

    def test_timed_code_backend_compiles_into_sequence_runtime(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
            control_backend="timed_code",
        )
        authorization = bridge.authorize_user_task("set throttle to full power for five seconds")
        result = bridge.submit_control_artifact(
            {
                "schema_version": 1,
                "tick_hz": 10,
                "continue_after": True,
                "statements": [
                    {
                        "op": "hold_for",
                        "duration_ticks": 50,
                        "controls": complete_controls(throttle=1.0),
                    }
                ],
            },
            expected_task_generation=authorization["generation"],
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "timed_code")
        self.assertEqual(bridge.control_status()["active_plan"]["segments"][0]["u"][3], 100)

    def test_reactive_policy_backend_accepts_bounded_policy(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
            control_backend="reactive_policy",
        )
        authorization = bridge.authorize_user_task("accelerate until 55 knots")
        laws = {
            name: {"kind": "constant", "value": value}
            for name, value in complete_controls(throttle=1.0).items()
        }
        result = bridge.submit_control_artifact(
            {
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
                "on_complete": complete_controls(throttle=0.5),
                "on_timeout": complete_controls(throttle=0.0),
            },
            expected_task_generation=authorization["generation"],
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "reactive_policy")
        self.assertEqual(bridge.control_status()["active_stage_name"], "accelerate")

    def test_explanatory_question_does_not_grant_control_authority(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        self.assertIsNone(bridge.authorize_user_task("What is an engine failure?"))

    def test_explanatory_control_question_cannot_bypass_authority_check(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        current = bridge.authorize_user_task("保持轻微抬头并维持 74 节")

        update = bridge.authorize_user_task(
            "为什么需要压平机头？",
            source="fast_route",
            confirmed_control_intent=True,
        )

        self.assertIsNotNone(current)
        self.assertIsNone(update)
        self.assertEqual(
            bridge.control_runtime.current_task().description,
            "保持轻微抬头并维持 74 节",
        )

    def test_confirmed_control_intent_authorizes_unlisted_command_wording(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        prompt = "把仰角调整到 8 度"
        direct_authorization = bridge.authorize_user_task(prompt)
        self.assertIsNotNone(direct_authorization)
        self.assertEqual(direct_authorization["description"], prompt)

        authorization = bridge.authorize_user_task(
            prompt,
            source="fast_route",
            confirmed_control_intent=True,
        )

        self.assertIsNotNone(authorization)
        self.assertEqual(authorization["description"], prompt)

    def test_full_power_until_speed_authorizes_control_task(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        authorization = bridge.authorize_user_task("加满动力，直到航速到达 55 节。")
        self.assertIsNotNone(authorization)
        self.assertIn("55 节", authorization["description"])

    def test_level_nose_phrase_updates_active_task(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        first = bridge.authorize_user_task("保持轻微抬头并维持 74 节")
        self.assertIsNotNone(first)

        update = bridge.authorize_user_task(
            "现在已经是 1400 英尺了，我们需要稍微压平机头。你正好达到 1500 英尺。"
        )

        self.assertIsNotNone(update)
        self.assertEqual(update["kind"], "task_update")
        self.assertEqual(update["previous_description"], first["description"])

    def test_goal_feedback_does_not_preempt_plan_before_candidate_validation(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        first = bridge.authorize_user_task("缓慢爬升到 1800 英尺")
        self.assertIsNotNone(first)
        plan = {
            "schema_version": 1,
            "tick_hz": 10,
            "duration_ticks": 50,
            "continue_after": True,
            "segments": [{"kind": "hold", "ticks": 50, "u": [17, 0, 0, 85, 0, 0, 1, 0]}],
        }
        self.assertTrue(bridge.submit_control_sequence(plan)["ok"])
        active_plan_id = bridge.control_status()["active_plan"]["plan_id"]

        update = bridge.authorize_user_task("已经到达目标高度")

        self.assertIsNone(update)
        self.assertEqual(
            bridge.control_runtime.current_task().description,
            "缓慢爬升到 1800 英尺",
        )
        self.assertEqual(bridge.control_status()["active_plan"]["plan_id"], active_plan_id)

    def test_explicit_cancel_is_not_authorized_as_a_new_task(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        bridge.authorize_user_task("缓慢爬升到 1800 英尺")
        self.assertIsNone(bridge.authorize_user_task("我来接管"))

        result = bridge.handle_control_cancel_command("我来接管")

        self.assertTrue(result["ok"])
        self.assertIsNone(bridge.control_runtime.current_task())

    def test_workflow_gate_blocks_write_action(self):
        workflow = SopWorkflowEngine()
        workflow.state.stage_id = "before_takeoff"
        snap = make_snapshot()
        snap.flaps_ratio = 0.2
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
            workflow_engine=workflow,
        )
        out = bridge.execute("set_throttle", {"value": 0.7})
        self.assertFalse(out["ok"])
        self.assertIn("workflow_gate_blocked", out["error"])
        self.assertIn("workflow", out)

    def test_write_action_blocked_by_guard(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=False),
            executor=StubExecutor(),
        )
        out = bridge.execute("set_throttle", {"value": 0.7})
        self.assertFalse(out["ok"])
        self.assertFalse(out["guard_allowed"])
        self.assertIn("blocked_by_test_guard", out["guard_violations"])

    def test_control_sequence_runtime_bypasses_workflow_and_guard(self):
        workflow = SopWorkflowEngine()
        workflow.state.stage_id = "before_takeoff"
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=False),
            executor=StubExecutor(),
            workflow_engine=workflow,
        )
        plan = ActionPlan(
            "control_sequence_runtime",
            ControlMode.SUPERVISED_AUTO,
            [Action(ActionType.SET_THROTTLE, 1.0, "control_sequence")],
        )
        out = bridge._exec_write_action(plan)
        self.assertTrue(out["ok"])
        self.assertEqual(out["write_path"], "direct_control_sequence")
        self.assertNotIn("guard_allowed", out)

    def test_write_action_success(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        out = bridge.execute("set_gear", {"down": True})
        self.assertTrue(out["ok"])
        self.assertEqual(out["executed"], ["set_gear"])

    def test_new_control_tools_are_supported(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        self.assertTrue(bridge.execute("set_roll_cmd", {"value": 0.2})["ok"])
        self.assertTrue(bridge.execute("set_pitch_cmd", {"value": 0.1})["ok"])
        self.assertTrue(bridge.execute("set_rudder_cmd", {"value": -0.3})["ok"])
        self.assertTrue(bridge.execute("set_speedbrake", {"value": 0.5})["ok"])

    def test_closed_loop_target_pitch_returns_structured_result(self):
        snap = make_snapshot()
        snap.pitch_deg = 8.0
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        out = bridge.execute("set_target_pitch_deg", {"value": 8.0})
        self.assertTrue(out["ok"])
        self.assertIn("target_pitch_deg", out)
        self.assertIn("final_pitch_deg", out)
        self.assertIn("steps", out)
        self.assertIn("executed", out)

    def test_closed_loop_turn_heading_returns_structured_result(self):
        snap = make_snapshot()
        snap.heading_true_deg = 270.0
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        out = bridge.execute("turn_to_heading", {"heading_deg": 270.0})
        self.assertTrue(out["ok"])
        self.assertIn("target_heading_deg", out)
        self.assertIn("final_heading_deg", out)
        self.assertIn("final_heading_error_deg", out)
        self.assertIn("steps", out)
        self.assertIn("executed", out)

    def test_closed_loop_tools_can_run_async(self):
        snap = make_snapshot()
        snap.pitch_deg = 8.0
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=StubGuard(allow=True),
            executor=StubExecutor(),
        )
        out = bridge.execute_async("set_target_pitch_deg", {"value": 8.0})
        self.assertTrue(out["ok"])
        self.assertTrue(out["accepted"])
        self.assertEqual(out["mode"], "async")
        self.assertIn("job_id", out)

    def test_sop_blocks_write_action_with_situation_context(self):
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=make_snapshot()),
            situation_engine=StubSituationEngine(FakeSituation(risks=["overspeed_risk"])),
            guard=ActionGuard(sop_policy=SopPolicy.default()),
            executor=StubExecutor(),
        )
        out = bridge.execute("set_flaps", {"value": 0.5})
        self.assertFalse(out["ok"])
        self.assertFalse(out["guard_allowed"])
        self.assertTrue(any("SOP blocks flap change" in item for item in out["guard_violations"]))

    def test_sop_blocks_closed_loop_heading_delta(self):
        snap = make_snapshot()
        snap.heading_true_deg = 0.0
        bridge = AgentToolBridge(
            monitor=StubMonitor(latest=snap),
            situation_engine=StubSituationEngine(),
            guard=ActionGuard(sop_policy=SopPolicy.default()),
            executor=StubExecutor(),
        )
        out = bridge.execute("turn_to_heading", {"heading_deg": 120.0})
        self.assertFalse(out["ok"])
        self.assertIn("sop_guard_blocked", out["error"])
        self.assertTrue(any("large heading change" in item for item in out["guard_violations"]))


if __name__ == "__main__":
    unittest.main()
