from __future__ import annotations

"""Backend tool bridge and fast command router.

Core responsibilities:
- Parse high-confidence commands in the legacy fast path.
- Execute ControlSequencePlan writes directly during architecture testing.
- Keep all aircraft state reads and control writes behind AgentToolBridge.

The UI and voice layers should not read or write X-Plane directly.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .aircraft_profile import AircraftProfile, ReactivePolicyTuning
from .background_tools import BackgroundToolRunner
from .control_authority import ControlRuntimeMode
from .control_backend import ControlBackend
from .control_sequence import parse_control_plan
from .control_sequence_runtime import ControlSequenceRuntime
from .copilot_core import Action, ActionPlan, ActionType, ControlMode
from .copilot_guard_executor import ActionExecutor, ActionGuard
from .copilot_situation import SituationInferenceEngine
from .copilot_state_monitor import FlightStateMonitor
from .flight_policy import flight_policy_tool_schema, parse_flight_policy
from .flight_policy_runtime import FlightPolicyRuntime
from .jev_control import jev_goal_tool_schema, parse_jev_goal
from .jev_control_runtime import JevControlRuntime
from .live_state_summary import LiveStateSummary
from .navigation_context import (
    build_navigation_context,
    compact_snapshot,
    format_navigation_query,
)
from .sop_workflow import SopWorkflowEngine
from .timed_control_program import (
    compile_timed_control_program,
    timed_control_tool_schema,
)
from .utterance_analysis import UtteranceAct, UtteranceAnalysis, analyze_utterance


def _extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start : end + 1])


def parse_tool_arguments_object(text: str) -> dict[str, Any]:
    """Parse one tool object with narrowly scoped provider-suffix compatibility."""

    raw = (text or "{}").strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        try:
            value, end = json.JSONDecoder().raw_decode(raw)
        except json.JSONDecodeError:
            raise
        trailing = raw[end:].strip()
        if trailing not in {"'", '"', "}"}:
            raise
    if not isinstance(value, dict):
        raise TypeError("tool arguments must be an object")
    return value


def parse_agent_payload(text: str) -> tuple[str, str]:
    raw = (text or "").strip()
    if not raw:
        return "模型返回空内容。", "模型返回空内容。"
    try:
        data = _extract_json_object(raw)
        reply = str(data.get("reply", "")).strip()
        overlay = str(data.get("overlay", "")).strip()
        if not reply:
            raise ValueError("Missing non-empty 'reply' field.")
        if not overlay:
            overlay = reply[:90]
        return reply, overlay[:120]
    except Exception:
        reply = raw
        overlay = raw.replace("\n", " ").replace("\r", " ").strip()[:90]
        return reply, overlay


@dataclass
class ChatState:
    history: list[dict[str, str]] = field(default_factory=list)
    max_turns: int = 20

    def append(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        max_items = self.max_turns * 2
        if len(self.history) > max_items:
            self.history = self.history[-max_items:]


@dataclass
class FastPathDecision:
    handled: bool
    kind: str
    immediate_reply: str
    overlay: str
    run_slow: bool = False
    tool_result: dict[str, Any] | None = None
    ui_summary: str | None = None


@dataclass
class FastActionPolicy:
    mode: str = "direct"


@dataclass
class FastPathPolicy:
    state_query_keywords: list[str] = field(
        default_factory=lambda: [
            "状态",
            "state",
            "phase",
            "当前情况",
            "现在情况",
            "飞行状态",
            "风险",
            "risks",
            "播报",
            "报告",
            "report",
        ]
    )
    action_policies: dict[str, FastActionPolicy] = field(default_factory=dict)
    max_abs_target_pitch_deg_fast: float = 10.0
    max_heading_delta_deg_fast: float = 45.0
    blocked_phases_for_fast_control: list[str] = field(default_factory=lambda: ["takeoff_roll", "landing_roll"])
    blocked_risks_for_fast_control: list[str] = field(
        default_factory=lambda: ["stall_risk", "overspeed_risk", "unstable_approach", "runway_excursion_risk"]
    )

    @classmethod
    def default(cls) -> "FastPathPolicy":
        return cls(
            action_policies={
                "set_throttle": FastActionPolicy(mode="direct"),
                "set_roll_cmd": FastActionPolicy(mode="direct"),
                "set_rudder_cmd": FastActionPolicy(mode="direct"),
                "set_speedbrake": FastActionPolicy(mode="direct"),
                "set_pitch_cmd": FastActionPolicy(mode="llm"),
                "set_target_pitch_deg": FastActionPolicy(mode="direct"),
                "turn_to_heading": FastActionPolicy(mode="direct"),
                "release_brakes": FastActionPolicy(mode="direct"),
                "set_flaps": FastActionPolicy(mode="llm"),
                "set_gear": FastActionPolicy(mode="llm"),
            }
        )


def _load_fast_path_policy(path: Path) -> FastPathPolicy:
    policy = FastPathPolicy.default()
    if not path.exists():
        return policy
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return policy
    if isinstance(raw, dict):
        keywords = raw.get("state_query_keywords")
        if isinstance(keywords, list) and keywords:
            policy.state_query_keywords = [str(item) for item in keywords if str(item).strip()]
        actions = raw.get("action_policies")
        if isinstance(actions, dict):
            parsed: dict[str, FastActionPolicy] = {}
            for name, value in actions.items():
                if not isinstance(name, str) or not isinstance(value, dict):
                    continue
                mode = str(value.get("mode", "direct")).strip().lower()
                if mode not in {"direct", "llm"}:
                    mode = "direct"
                parsed[name] = FastActionPolicy(mode=mode)
            if parsed:
                policy.action_policies = parsed
        if "max_abs_target_pitch_deg_fast" in raw:
            try:
                policy.max_abs_target_pitch_deg_fast = float(raw["max_abs_target_pitch_deg_fast"])
            except Exception:
                pass
        if "max_heading_delta_deg_fast" in raw:
            try:
                policy.max_heading_delta_deg_fast = float(raw["max_heading_delta_deg_fast"])
            except Exception:
                pass
        blocked_phases = raw.get("blocked_phases_for_fast_control")
        if isinstance(blocked_phases, list):
            policy.blocked_phases_for_fast_control = [str(item) for item in blocked_phases if str(item).strip()]
        blocked_risks = raw.get("blocked_risks_for_fast_control")
        if isinstance(blocked_risks, list):
            policy.blocked_risks_for_fast_control = [str(item) for item in blocked_risks if str(item).strip()]
    return policy


def load_fast_path_policy(base_dir: Path) -> FastPathPolicy:
    for path in (base_dir / "fast_path_policy.json", base_dir / "config" / "fast_path_policy.json"):
        if path.exists():
            return _load_fast_path_policy(path)
    return FastPathPolicy.default()


def _log_agent_action(plan, latest, situation, guard_result, exec_result, result):
    # 数据采集钩子：DATA_COLLECTION 未启用时零开销。采集异常不得影响主流程。
    try:
        from .data_collector import get_collector

        collector = get_collector()
        if collector is None:
            return
        collector.log_agent_action(plan, latest, situation, guard_result, exec_result, result)
    except Exception:
        pass


def _log_control_sequence_event(event: Any) -> None:
    try:
        from .data_collector import get_collector

        collector = get_collector()
        if collector is not None:
            collector.log_control_sequence_event(event)
    except Exception:
        pass


class AgentToolBridge:
    """Backend entry point for state reads, direct sequences, and legacy tools."""

    def __init__(
        self,
        *,
        monitor: FlightStateMonitor,
        situation_engine: SituationInferenceEngine,
        guard: ActionGuard,
        executor: ActionExecutor,
        workflow_engine: SopWorkflowEngine | None = None,
        control_mode: ControlRuntimeMode | None = None,
        control_backend: str | ControlBackend | None = None,
        aircraft_profile: AircraftProfile | None = None,
    ) -> None:
        self.monitor = monitor
        self.state_summary = LiveStateSummary(monitor)
        self.situation_engine = situation_engine
        self.guard = guard
        self.executor = executor
        self.workflow_engine = workflow_engine
        self.background = BackgroundToolRunner()
        self.control_backend = ControlBackend.from_value(control_backend)
        self.aircraft_profile = aircraft_profile or AircraftProfile()
        if self.control_backend == ControlBackend.JEV_CONTROL:
            low_level = os.getenv("JEV_LOW_LEVEL", "direct").strip().lower()
            runtime_class = JevControlRuntime
            runtime_options = {}
            if low_level == "autopilot":
                from .jev_autopilot_runtime import JevAutopilotRuntime
                from .flight_skills import skills_enabled
                from .xplane_autopilot import XPlaneAutopilot
                runtime_class = JevAutopilotRuntime
                if skills_enabled():
                    from .flight_skill_runtime import FlightSkillRuntime
                    runtime_class = FlightSkillRuntime
                runtime_options["autopilot"] = XPlaneAutopilot(
                    xp_host=self.executor.xp_host, xp_port=self.executor.xp_port,
                    timeout_ms=self.executor.timeout_ms)
            elif low_level != "direct":
                raise ValueError("JEV_LOW_LEVEL must be direct or autopilot")
            self.control_runtime = runtime_class(
                read_state=self.monitor.get_latest,
                read_summary=self.state_summary.read,
                write_action=self._exec_write_action,
                mode=control_mode,
                control_signs=tuple(getattr(self.executor, name, 1.0) for name in
                                    ("pitch_cmd_sign", "roll_cmd_sign", "rudder_cmd_sign")),
                on_event=_log_control_sequence_event,
                **runtime_options,
            )
        elif self.control_backend == ControlBackend.REACTIVE_POLICY:
            max_state_age_env = os.getenv("CONTROL_POLICY_MAX_STATE_AGE_S")
            self.control_runtime = FlightPolicyRuntime(
                read_state=self.monitor.get_latest,
                write_action=self._exec_write_action,
                mode=control_mode,
                tuning=self.aircraft_profile.reactive_policy,
                max_state_age_s=(
                    float(max_state_age_env) if max_state_age_env else None
                ),
                on_event=_log_control_sequence_event,
            )
        else:
            # Timed code is compiled into the existing deterministic sequence runtime.
            self.control_runtime = ControlSequenceRuntime(
                write_action=self._exec_write_action,
                mode=control_mode,
                replan_lead_s=float(os.getenv("CONTROL_REPLAN_LEAD_S", "3.0")),
                grace_s=float(os.getenv("CONTROL_REPLAN_GRACE_S", "0.5")),
                on_event=_log_control_sequence_event,
            )

    @property
    def control_tool_name(self) -> str:
        return self.control_backend.tool_name

    @property
    def legacy_control_enabled(self) -> bool:
        return (os.getenv("COPILOT_ENABLE_LEGACY_TOOLS") or "").strip().lower() in {"1", "true", "yes", "on"}

    def start(self) -> None:
        self.control_runtime.start()

    def stop(self) -> None:
        self.control_runtime.stop()

    def authorize_user_task(
        self,
        prompt: str,
        *,
        source: str = "pilot",
        confirmed_control_intent: bool = False,
        analysis: UtteranceAnalysis | None = None,
    ) -> dict[str, Any] | None:
        current_task = self.control_runtime.current_task()
        analysis = analysis or analyze_utterance(
            prompt,
            has_active_task=current_task is not None,
        )
        # Kept for call compatibility. Authority is granted only by the structured
        # utterance result, so a caller cannot turn a question into a command.
        _ = confirmed_control_intent
        if (
            analysis.has(UtteranceAct.CANCEL)
            or analysis.is_explanatory_only
            or not analysis.requests_control
        ):
            return None
        is_task_update = current_task is not None
        authorization = self.control_runtime.authorize_task(prompt, source=source)
        return {
            "task_id": authorization.task_id,
            "description": authorization.description,
            "expires_at_s": authorization.expires_at_s,
            "generation": authorization.generation,
            "kind": "task_update" if is_task_update else "new_task",
            "previous_description": authorization.previous_description,
            "previous_plan": authorization.previous_plan,
        }

    def control_status(self) -> dict[str, Any]:
        status = self.control_runtime.status()
        status.setdefault("backend", self.control_backend.value)
        status.setdefault("active_artifact", status.get("active_plan"))
        return status

    def planning_context(self, context: dict[str, Any]) -> dict[str, Any]:
        context["aircraft_profile"] = self.aircraft_profile.to_dict()
        if getattr(self.control_runtime, "low_level", None) == "autopilot":
            # This legacy envelope belongs to the old in-air maneuver executor, not departure skills.
            context["aircraft_profile"].pop("allowed_phases", None)
        aircraft = os.getenv("COPILOT_PLANNING_AIRCRAFT", "").strip()
        if self.control_backend == ControlBackend.JEV_CONTROL and aircraft and aircraft.upper() not in {"C172", "C172SP"}:
            context["aircraft_profile"] = {
                "aircraft_icao": aircraft, "source": "experiment_configuration",
                "performance_limits_available": False,
            }
            # The legacy C172 classifier/workflow is not valid for this experiment's aircraft.
            if context.get("available", True):
                context.update(phase="unclassified", confidence=0.0, evidence=[], risks=[], workflow=None)
        return context

    def _backend_mismatch(self, requested_backend: ControlBackend) -> dict[str, Any]:
        return {
            "ok": False,
            "error": "control_backend_mismatch",
            "active_backend": self.control_backend.value,
            "requested_backend": requested_backend.value,
        }

    def submit_control_sequence(
        self,
        arguments: dict[str, Any],
        *,
        expected_task_generation: int | None = None,
        predecessor_plan_id: str | None = None,
        replace_active: bool = False,
    ) -> dict[str, Any]:
        if self.control_backend != ControlBackend.SEQUENCE:
            return self._backend_mismatch(ControlBackend.SEQUENCE)
        if self.control_runtime.current_task() is None:
            return {"ok": False, "error": "task_not_authorized"}
        try:
            plan = parse_control_plan(arguments)
        except (TypeError, ValueError) as exc:
            return {
                "ok": False,
                "error": "invalid_control_plan",
                "detail": str(exc),
            }
        return self.control_runtime.submit(
            plan,
            expected_task_generation=expected_task_generation,
            predecessor_plan_id=predecessor_plan_id,
            replace_active=replace_active,
        )

    def submit_timed_control_program(
        self,
        arguments: dict[str, Any],
        *,
        expected_task_generation: int | None = None,
        predecessor_plan_id: str | None = None,
        replace_active: bool = False,
    ) -> dict[str, Any]:
        if self.control_backend != ControlBackend.TIMED_CODE:
            return self._backend_mismatch(ControlBackend.TIMED_CODE)
        if self.control_runtime.current_task() is None:
            return {"ok": False, "error": "task_not_authorized"}
        try:
            plan = compile_timed_control_program(arguments)
        except (TypeError, ValueError) as exc:
            return {
                "ok": False,
                "error": "invalid_timed_control_program",
                "detail": str(exc),
            }
        result = self.control_runtime.submit(
            plan,
            expected_task_generation=expected_task_generation,
            predecessor_plan_id=predecessor_plan_id,
            replace_active=replace_active,
        )
        result.setdefault("backend", self.control_backend.value)
        return result

    def submit_flight_policy(
        self,
        arguments: dict[str, Any],
        *,
        expected_task_generation: int | None = None,
        predecessor_plan_id: str | None = None,
        replace_active: bool = False,
    ) -> dict[str, Any]:
        if self.control_backend != ControlBackend.REACTIVE_POLICY:
            return self._backend_mismatch(ControlBackend.REACTIVE_POLICY)
        if self.control_runtime.current_task() is None:
            return {"ok": False, "error": "task_not_authorized"}
        try:
            policy = parse_flight_policy(
                arguments,
                tuning=self.aircraft_profile.reactive_policy,
            )
        except (TypeError, ValueError) as exc:
            return {
                "ok": False,
                "error": "invalid_flight_policy",
                "detail": str(exc),
            }
        return self.control_runtime.submit(
            policy,
            expected_task_generation=expected_task_generation,
            predecessor_plan_id=predecessor_plan_id,
            replace_active=replace_active,
        )

    def submit_jev_goal(self, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        if self.control_backend != ControlBackend.JEV_CONTROL:
            return self._backend_mismatch(ControlBackend.JEV_CONTROL)
        try:
            if arguments.get("update") == "keep" and getattr(self.control_runtime, "supports_skill_policy", False):
                return self.control_runtime.keep(arguments, **kwargs)
            goal = parse_jev_goal(arguments)
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": "invalid_jev_goal", "detail": str(exc)}
        return self.control_runtime.submit(goal, **kwargs)

    def submit_control_artifact(
        self,
        arguments: dict[str, Any],
        *,
        expected_task_generation: int | None = None,
        predecessor_plan_id: str | None = None,
        replace_active: bool = False,
        expected_stage_revision: int | None = None,
    ) -> dict[str, Any]:
        submit = {
            ControlBackend.SEQUENCE: self.submit_control_sequence,
            ControlBackend.TIMED_CODE: self.submit_timed_control_program,
            ControlBackend.REACTIVE_POLICY: self.submit_flight_policy,
            ControlBackend.JEV_CONTROL: self.submit_jev_goal,
        }[self.control_backend]
        stage_check = ({"expected_stage_revision": expected_stage_revision}
                       if expected_stage_revision is not None and self.control_backend == ControlBackend.JEV_CONTROL else {})
        return submit(
            arguments,
            expected_task_generation=expected_task_generation,
            predecessor_plan_id=predecessor_plan_id,
            replace_active=replace_active,
            **stage_check,
        )

    def replace_control_task(
        self,
        prompt: str,
        arguments: dict[str, Any],
        *,
        source: str = "control_planner",
        expected_current_generation: int | None,
    ) -> dict[str, Any]:
        """Validate a candidate artifact before atomically replacing its task."""

        if self.control_backend == ControlBackend.SEQUENCE:
            invalid_error = "invalid_control_plan"
        elif self.control_backend == ControlBackend.TIMED_CODE:
            invalid_error = "invalid_timed_control_program"
        elif self.control_backend == ControlBackend.JEV_CONTROL:
            invalid_error = "invalid_jev_goal"
        else:
            invalid_error = "invalid_flight_policy"

        try:
            if self.control_backend == ControlBackend.SEQUENCE:
                artifact = parse_control_plan(arguments)
            elif self.control_backend == ControlBackend.TIMED_CODE:
                artifact = compile_timed_control_program(arguments)
            elif self.control_backend == ControlBackend.JEV_CONTROL:
                artifact = parse_jev_goal(arguments)
            else:
                artifact = parse_flight_policy(
                    arguments,
                    tuning=self.aircraft_profile.reactive_policy,
                )
        except (TypeError, ValueError) as exc:
            return {
                "ok": False,
                "error": invalid_error,
                "detail": str(exc),
            }
        result = self.control_runtime.authorize_and_submit(
            prompt,
            artifact,
            source=source,
            expected_current_generation=expected_current_generation,
        )
        result.setdefault("backend", self.control_backend.value)
        return result

    def handle_control_cancel_command(
        self,
        prompt: str,
        *,
        analysis: UtteranceAnalysis | None = None,
    ) -> dict[str, Any] | None:
        analysis = analysis or analyze_utterance(
            prompt,
            has_active_task=self.control_runtime.current_task() is not None,
        )
        if not analysis.has(UtteranceAct.CANCEL):
            return None
        self.control_runtime.request_cancel(source="explicit_command")
        return {
            "ok": True,
            "authority": "control_cancelled",
            "message": "control_sequence_cancelled",
        }

    @staticmethod
    def tool_schemas(
        include_legacy: bool | None = None,
        control_backend: str | ControlBackend | None = None,
        reactive_tuning: ReactivePolicyTuning | None = None,
    ) -> list[dict[str, Any]]:
        del include_legacy
        backend = ControlBackend.from_value(control_backend)
        state_tool = {"type": "function", "function": {"name": "get_flight_state", "description": "Read current aircraft state, inferred phase/risks, authorized task, active control artifact, and control authority.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
        vector_schema = {
            "type": "array",
            "description": (
                "Exactly eight quantized integers in fixed order: pitch [-100,100], roll [-100,100], "
                "rudder [-100,100], throttle [-100,100], speedbrake [-50,150], flaps [0,100], "
                "gear {0,1}, parkbrake {0,1}. Pitch, roll, and rudder are sustained control inputs, "
                "not target angles or rates."
            ),
            "items": {"type": "integer", "minimum": -100, "maximum": 150},
            "minItems": 8,
            "maxItems": 8,
        }
        sequence_tool = {
            "type": "function",
            "function": {
                "name": "execute_control_sequence_plan",
                "description": "Submit one deterministic 10 Hz multi-channel control sequence. Normal plans contain exactly 50 ticks (5 seconds). Values are integer hundredths except binary gear and parkbrake.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "schema_version": {"type": "integer", "enum": [1]},
                        "tick_hz": {"type": "integer", "enum": [10]},
                        "duration_ticks": {"type": "integer", "minimum": 10, "maximum": 50},
                        "continue_after": {"type": "boolean"},
                        "segments": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "oneOf": [
                                    {
                                        "type": "object",
                                        "properties": {"kind": {"type": "string", "enum": ["hold"]}, "ticks": {"type": "integer", "minimum": 1, "maximum": 50}, "u": vector_schema},
                                        "required": ["kind", "ticks", "u"],
                                        "additionalProperties": False,
                                    },
                                    {
                                        "type": "object",
                                        "properties": {"kind": {"type": "string", "enum": ["ramp"]}, "ticks": {"type": "integer", "minimum": 2, "maximum": 50}, "from": vector_schema, "to": vector_schema},
                                        "required": ["kind", "ticks", "from", "to"],
                                        "additionalProperties": False,
                                    },
                                    {
                                        "type": "object",
                                        "properties": {"kind": {"type": "string", "enum": ["samples"]}, "values": {"type": "array", "minItems": 1, "maxItems": 50, "items": vector_schema}},
                                        "required": ["kind", "values"],
                                        "additionalProperties": False,
                                    },
                                ]
                            },
                        },
                    },
                    "required": ["schema_version", "tick_hz", "duration_ticks", "continue_after", "segments"],
                    "additionalProperties": False,
                },
            },
        }
        control_tool = {
            ControlBackend.SEQUENCE: sequence_tool,
            ControlBackend.TIMED_CODE: timed_control_tool_schema(),
            ControlBackend.REACTIVE_POLICY: flight_policy_tool_schema(reactive_tuning),
            ControlBackend.JEV_CONTROL: jev_goal_tool_schema(),
        }[backend]
        return [state_tool, control_tool]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "get_flight_state":
                return self._get_flight_state()
            if name == "execute_control_sequence_plan":
                return self.submit_control_sequence(arguments)
            if name == "execute_timed_control_program":
                return self.submit_timed_control_program(arguments)
            if name == "execute_flight_policy":
                return self.submit_flight_policy(arguments)
            if name == "execute_jev_goal":
                return self.submit_jev_goal(arguments)
            if not self.legacy_control_enabled:
                return {
                    "ok": False,
                    "error": "legacy_control_disabled",
                    "violations": ["legacy_control_disabled"],
                }
            if name == "set_throttle":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_THROTTLE, value=float(arguments.get("value")), reason="llm_tool_call")]))
            if name == "set_roll_cmd":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_ROLL_CMD, value=float(arguments.get("value")), reason="llm_tool_call")]))
            if name == "set_pitch_cmd":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_PITCH_CMD, value=float(arguments.get("value")), reason="llm_tool_call")]))
            if name == "set_rudder_cmd":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_RUDDER_CMD, value=float(arguments.get("value")), reason="llm_tool_call")]))
            if name == "set_speedbrake":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_SPEEDBRAKE, value=float(arguments.get("value")), reason="llm_tool_call")]))
            if name == "set_target_pitch_deg":
                timeout_s = float(arguments.get("timeout_s", 4.0))
                return self._set_target_pitch_deg(float(arguments.get("value")), timeout_s=timeout_s)
            if name == "turn_to_heading":
                timeout_s = float(arguments.get("timeout_s", 8.0))
                return self._turn_to_heading(float(arguments.get("heading_deg")), timeout_s=timeout_s)
            if name == "set_flaps":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_FLAPS, value=float(arguments.get("value")), reason="llm_tool_call")]))
            if name == "set_gear":
                down = bool(arguments.get("down"))
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.SET_GEAR, value=1 if down else 0, reason="llm_tool_call")]))
            if name == "release_brakes":
                return self._exec_write_action(ActionPlan(requested_by="llm_tool", mode=ControlMode.ASSISTED, actions=[Action(type=ActionType.RELEASE_BRAKES, value=0, reason="llm_tool_call")]))
            return {"ok": False, "error": f"Unsupported tool: {name}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def execute_plan(self, plan: ActionPlan) -> dict[str, Any]:
        if not self.legacy_control_enabled:
            return {
                "ok": False,
                "error": "legacy_control_disabled",
                "violations": ["legacy_control_disabled"],
                "executed": [],
            }
        return self._exec_write_action(plan)

    def execute_async(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.legacy_control_enabled:
            return self.execute(name, arguments)
        if name not in {"set_target_pitch_deg", "turn_to_heading"}:
            return self.execute(name, arguments)

        args = dict(arguments)
        job_id = self.background.submit(name, args, lambda: self.execute(name, args))
        return {
            "ok": True,
            "accepted": True,
            "mode": "async",
            "job_id": job_id,
            "tool": name,
            "args": args,
            "message": "accepted_for_background_execution",
        }

    def _get_flight_state(self) -> dict[str, Any]:
        latest = self.monitor.get_latest()
        if latest is None:
            return {"ok": False, "error": self.monitor.get_last_error() or "no_samples", "state": None}
        win10 = self._semantic_window(10.0)
        win30 = self._semantic_window(30.0)
        situation = self.situation_engine.infer(latest, win10, win30)
        state = {
            "latest": compact_snapshot(latest),
            "navigation": build_navigation_context(latest),
            "summary": self.state_summary.read(),
            "phase": situation.phase,
            "confidence": situation.confidence,
            "evidence": situation.evidence,
            "risks": situation.risks,
            "control": self.control_status(),
            "aircraft_profile": self.aircraft_profile.to_dict(),
        }
        if self.workflow_engine is not None:
            state["workflow"] = self.workflow_engine.infer_report(situation, latest).to_prompt_dict()
        return {"ok": True, "error": self.monitor.get_last_error(), "state": self.planning_context(state)}

    def _semantic_window(self, seconds: float) -> list[Any]:
        sampled = getattr(self.monitor, "get_window_sampled", None)
        if callable(sampled):
            return sampled(seconds, max_hz=2.0)
        return self.monitor.get_window(seconds)

    def _exec_write_action(self, plan: ActionPlan) -> dict[str, Any]:
        direct_sequence_write = plan.requested_by in {
            "control_sequence_runtime",
            "control_sequence_handoff",
            "flight_policy_runtime",
            "flight_policy_handoff",
            "c172_autopilot_assist",
        }
        log_action = not direct_sequence_write
        latest = self.monitor.get_latest()
        if latest is None and not direct_sequence_write:
            result = {"ok": False, "error": "no_latest_snapshot_for_guard", "executed": []}
            if log_action:
                _log_agent_action(plan, latest, None, None, None, result)
            return result
        situation = None
        if direct_sequence_write:
            guard_result = None
        else:
            situation = self.situation_engine.infer(latest, self._semantic_window(10.0), self._semantic_window(30.0))
            workflow_block = self._check_workflow_plan(plan, latest, situation)
            if workflow_block is not None:
                if log_action:
                    _log_agent_action(plan, latest, situation, None, None, workflow_block)
                return workflow_block
            guard_result = self.guard.check(plan, latest, situation)
        # 打印实际发出的命令（便于调试）
        cmd_str = ", ".join(f"{a.type.value}={a.value:+.3f}" for a in plan.actions)
        guard_str = "DIRECT" if direct_sequence_write else ("OK" if guard_result.allowed else f"BLOCKED({guard_result.violations})")
        if (os.getenv("COPILOT_LOG_CONTROL_FRAMES") or "").strip().lower() in {"1", "true", "yes", "on"}:
            state_str = "" if latest is None else (
                f" (pitch={latest.pitch_deg:+.1f}° roll={latest.roll_deg:+.1f}° "
                f"ias={latest.airspeed_kts:.0f}kt alt={latest.altitude_ft:.0f}ft)"
            )
            print(f"  [CTRL] {cmd_str}  path={guard_str}{state_str}", flush=True)
        exec_result = (
            self.executor.execute_direct(plan)
            if direct_sequence_write
            else self.executor.execute(plan, guard_result)
        )
        result = {"ok": exec_result.success, "executed": exec_result.executed, "error": exec_result.error}
        if direct_sequence_write:
            result["write_path"] = "direct_control_sequence"
        else:
            result["guard_allowed"] = guard_result.allowed
            result["guard_violations"] = guard_result.violations
        if log_action:
            _log_agent_action(plan, latest, situation, guard_result, exec_result, result)
        return result

    @staticmethod
    def _clamp(value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    @staticmethod
    def _heading_error(target_deg: float, current_deg: float) -> float:
        return (target_deg - current_deg + 540.0) % 360.0 - 180.0

    def _wait_next_snapshot(self, prev_ts: float | None, *, max_wait_s: float = 0.8):
        deadline = time.time() + max_wait_s
        while time.time() < deadline:
            latest = self.monitor.get_latest()
            if latest is not None:
                cur_ts = float(latest.timestamp_s)
                if prev_ts is None or cur_ts > prev_ts + 1e-4:
                    return latest
            time.sleep(0.05)
        return self.monitor.get_latest()

    def _set_target_pitch_deg(self, target_deg: float, *, timeout_s: float = 6.0) -> dict[str, Any]:
        target_deg = self._clamp(float(target_deg), -15.0, 20.0)
        timeout_s = self._clamp(float(timeout_s), 1.0, 12.0)
        sop_block = self._check_sop_target("set_target_pitch_deg", value=target_deg)
        if sop_block is not None:
            return {**sop_block, "target_pitch_deg": target_deg}
        start = time.time()
        steps = 0
        last_exec: dict[str, Any] | None = None
        achieved = False
        last_err: float | None = None
        cmd_sign = 1.0
        sign_flipped = False

        while (time.time() - start) < timeout_s:
            latest = self.monitor.get_latest()
            if latest is None:
                return {"ok": False, "error": "no_latest_snapshot_for_control_loop", "executed": [], "target_pitch_deg": target_deg}
            err = target_deg - float(latest.pitch_deg)
            if abs(err) <= 1.5:
                achieved = True
                break
            if last_err is not None and (abs(err) > abs(last_err) + 0.8) and not sign_flipped:
                cmd_sign *= -1.0
                sign_flipped = True
            pitch_cmd = self._clamp(err * 0.08 * cmd_sign, -0.45, 0.45)
            # 闭环横滚阻尼：读当前 roll → 反方向打杆 → 主动压回 0（防止俯仰控制时横滚发散）
            roll_err = 0.0 - float(latest.roll_deg)
            roll_cmd = self._clamp(roll_err * 0.02, -0.3, 0.3)
            last_exec = self._exec_write_action(
                ActionPlan(
                    requested_by="llm_tool_closed_loop",
                    mode=ControlMode.ASSISTED,
                    actions=[
                        Action(type=ActionType.SET_PITCH_CMD, value=pitch_cmd, reason="set_target_pitch_deg"),
                        Action(type=ActionType.SET_ROLL_CMD, value=roll_cmd, reason="set_target_pitch_deg_roll_damp"),
                    ],
                )
            )
            if not last_exec.get("ok"):
                return {
                    "ok": False,
                    "error": last_exec.get("error", "closed_loop_exec_failed"),
                    "guard_violations": last_exec.get("guard_violations", []),
                    "executed": last_exec.get("executed", []),
                    "target_pitch_deg": target_deg,
                }
            steps += 1
            last_err = err
            latest_after = self._wait_next_snapshot(float(latest.timestamp_s), max_wait_s=0.8)
            if latest_after is None:
                time.sleep(0.15)

        self._exec_write_action(
            ActionPlan(
                requested_by="llm_tool_closed_loop",
                mode=ControlMode.ASSISTED,
                actions=[
                    Action(type=ActionType.SET_PITCH_CMD, value=0.0, reason="set_target_pitch_deg_hold"),
                    Action(type=ActionType.SET_ROLL_CMD, value=0.0, reason="set_target_pitch_deg_hold_level"),
                    Action(type=ActionType.SET_RUDDER_CMD, value=0.0, reason="set_target_pitch_deg_hold_rudder"),
                ],
            )
        )
        final = self.monitor.get_latest()
        final_pitch = None if final is None else float(final.pitch_deg)
        return {
            "ok": achieved,
            "error": None if achieved else "target_pitch_not_reached_before_timeout",
            "target_pitch_deg": target_deg,
            "final_pitch_deg": final_pitch,
            "steps": steps,
            "control_sign_flipped": sign_flipped,
            "executed": [] if last_exec is None else last_exec.get("executed", []),
        }

    def _turn_to_heading(self, target_heading_deg: float, *, timeout_s: float = 16.0) -> dict[str, Any]:
        target = float(target_heading_deg) % 360.0
        timeout_s = self._clamp(float(timeout_s), 3.0, 30.0)
        sop_block = self._check_sop_target("turn_to_heading", heading_deg=target)
        if sop_block is not None:
            return {**sop_block, "target_heading_deg": target}
        start = time.time()
        steps = 0
        last_exec: dict[str, Any] | None = None
        achieved = False
        last_err: float | None = None
        cmd_sign = 1.0
        sign_flipped = False

        while (time.time() - start) < timeout_s:
            latest = self.monitor.get_latest()
            if latest is None:
                return {"ok": False, "error": "no_latest_snapshot_for_control_loop", "executed": [], "target_heading_deg": target}
            err = self._heading_error(target, float(latest.heading_true_deg))
            if abs(err) <= 4.0:
                achieved = True
                break
            if last_err is not None and (abs(err) > abs(last_err) + 6.0) and not sign_flipped:
                cmd_sign *= -1.0
                sign_flipped = True
            roll_cmd = self._clamp(err * 0.018 * cmd_sign, -0.55, 0.55)
            rudder_cmd = self._clamp(err * 0.01 * cmd_sign, -0.25, 0.25)
            last_exec = self._exec_write_action(
                ActionPlan(
                    requested_by="llm_tool_closed_loop",
                    mode=ControlMode.ASSISTED,
                    actions=[
                        Action(type=ActionType.SET_ROLL_CMD, value=roll_cmd, reason="turn_to_heading"),
                        Action(type=ActionType.SET_RUDDER_CMD, value=rudder_cmd, reason="turn_to_heading"),
                        Action(type=ActionType.SET_PITCH_CMD, value=0.0, reason="turn_to_heading_keep_pitch"),
                    ],
                )
            )
            if not last_exec.get("ok"):
                return {
                    "ok": False,
                    "error": last_exec.get("error", "closed_loop_exec_failed"),
                    "guard_violations": last_exec.get("guard_violations", []),
                    "executed": last_exec.get("executed", []),
                    "target_heading_deg": target,
                }
            steps += 1
            last_err = err
            latest_after = self._wait_next_snapshot(float(latest.timestamp_s), max_wait_s=0.9)
            if latest_after is None:
                time.sleep(0.20)

        self._exec_write_action(
            ActionPlan(
                requested_by="llm_tool_closed_loop",
                mode=ControlMode.ASSISTED,
                actions=[
                    Action(type=ActionType.SET_ROLL_CMD, value=0.0, reason="turn_to_heading_hold"),
                    Action(type=ActionType.SET_RUDDER_CMD, value=0.0, reason="turn_to_heading_hold"),
                    Action(type=ActionType.SET_PITCH_CMD, value=0.0, reason="turn_to_heading_hold"),
                ],
            )
        )
        final = self.monitor.get_latest()
        final_heading = None if final is None else float(final.heading_true_deg)
        final_err = None if final_heading is None else self._heading_error(target, final_heading)
        return {
            "ok": achieved,
            "error": None if achieved else "target_heading_not_reached_before_timeout",
            "target_heading_deg": target,
            "final_heading_deg": final_heading,
            "final_heading_error_deg": final_err,
            "steps": steps,
            "control_sign_flipped": sign_flipped,
            "executed": [] if last_exec is None else last_exec.get("executed", []),
        }

    def _check_sop_target(
        self,
        action_name: str,
        *,
        value: float | None = None,
        heading_deg: float | None = None,
    ) -> dict[str, Any] | None:
        policy = getattr(self.guard, "sop_policy", None)
        if policy is None:
            return None
        latest = self.monitor.get_latest()
        if latest is None:
            return {"ok": False, "error": "no_latest_snapshot_for_sop_guard", "executed": []}
        situation = self.situation_engine.infer(latest, self.monitor.get_window(10.0), self.monitor.get_window(30.0))
        heading_delta = None
        if heading_deg is not None:
            heading_delta = self._heading_error(float(heading_deg), float(latest.heading_true_deg))
        violations = policy.check_action(
            action_name,
            value=value,
            phase=str(getattr(situation, "phase", "") or ""),
            risks=getattr(situation, "risks", None) or [],
            heading_delta_deg=heading_delta,
        )
        if not violations:
            return None
        return {
            "ok": False,
            "error": "sop_guard_blocked: " + "; ".join(violations),
            "guard_allowed": False,
            "guard_violations": violations,
            "executed": [],
        }

    def _check_workflow_plan(self, plan: ActionPlan, latest, situation) -> dict[str, Any] | None:
        if self.workflow_engine is None:
            return None
        report = self.workflow_engine.infer_report(situation, latest)
        violations: list[str] = []
        for action in plan.actions:
            violations.extend(self.workflow_engine.check_action(action.type.value, report))
        if not violations:
            return None
        return {
            "ok": False,
            "error": "workflow_gate_blocked: " + "; ".join(violations),
            "guard_allowed": False,
            "guard_violations": violations,
            "workflow": report.to_prompt_dict(),
            "executed": [],
        }


class FastCommandRouter:
    """Rule-based low-latency router for common state/control requests."""

    THROTTLE_KEYWORDS = ("throttle", "油门", "推力", "动力")
    ROLL_KEYWORDS = ("roll", "bank", "横滚", "转弯", "转向", "转右", "转左", "左右滚转")
    PITCH_KEYWORDS = (
        "pitch",
        "俯仰",
        "仰角",
        "俯角",
        "抬头",
        "低头",
        "机头",
        "压平",
        "拉平",
        "放平",
        "压低",
    )
    RUDDER_KEYWORDS = ("rudder", "方向舵", "脚舵", "偏航", "转向", "yaw")
    SPEEDBRAKE_KEYWORDS = ("speedbrake", "spoiler", "减速板", "扰流板", "减速", "刹车板")
    FLAPS_KEYWORDS = ("flaps", "襟翼")
    GEAR_KEYWORDS = ("gear", "起落架")
    BRAKE_KEYWORDS = ("brake", "刹车", "制动", "parking brake", "park brake", "松刹")
    HEADING_KEYWORDS = ("heading", "航向", "航向角", "turn to", "朝向", "对准")
    CARDINAL_TO_HEADING = {
        "north": 0.0,
        "south": 180.0,
        "east": 90.0,
        "west": 270.0,
        "北": 0.0,
        "南": 180.0,
        "东": 90.0,
        "西": 270.0,
    }

    def __init__(self, tools: AgentToolBridge, policy: FastPathPolicy | None = None) -> None:
        self.tools = tools
        self.policy = policy or FastPathPolicy.default()

    @staticmethod
    def _normalize(text: str) -> str:
        return (text or "").strip().lower()

    @staticmethod
    def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
        return any(keyword in text for keyword in keywords)

    @staticmethod
    def _extract_number_near_keywords(text: str, keywords: tuple[str, ...]) -> float | None:
        for keyword in keywords:
            idx = text.find(keyword)
            if idx < 0:
                continue
            match = re.search(r"(-?\d+(?:\.\d+)?)\s*%?", text[idx : idx + 48])
            if not match:
                continue
            value = float(match.group(1))
            if value > 1.0 and value <= 100.0:
                value /= 100.0
            return max(min(value, 1.0), -1.0)
        return None

    @staticmethod
    def _format_ratio(value: float) -> str:
        return f"{int(round(value * 100))}%"

    def _parse_throttle(self, text: str) -> float | None:
        if not self._contains_any(text, self.THROTTLE_KEYWORDS):
            return None
        if any(k in text for k in ("idle", "怠速", "收油", "减油", "reduce throttle", "cut throttle")):
            return 0.0
        if any(k in text for k in ("full", "最大", "全油门", "加满", "maximum", "max")):
            return 1.0
        for keyword in self.THROTTLE_KEYWORDS:
            index = text.find(keyword)
            if index < 0:
                continue
            match = re.search(r"(-?\d+(?:\.\d+)?)\s*(kt|kts|knot|knots|节)", text[index : index + 64])
            if match and "%" not in text[index : index + match.start()]:
                return None
        return self._extract_number_near_keywords(text, self.THROTTLE_KEYWORDS)

    def _parse_roll(self, text: str) -> float | None:
        if not self._contains_any(text, self.ROLL_KEYWORDS):
            return None
        if any(k in text for k in ("左转", "向左", "左滚", "bank left", "roll left")):
            return -0.4
        if any(k in text for k in ("右转", "向右", "右滚", "bank right", "roll right")):
            return 0.4
        return self._extract_number_near_keywords(text, self.ROLL_KEYWORDS)

    def _parse_pitch(self, text: str) -> float | None:
        if not self._contains_any(text, self.PITCH_KEYWORDS):
            return None
        value = self._extract_number_near_keywords(text, self.PITCH_KEYWORDS)
        return None if value is None else max(min(value, 0.5), -0.5)

    def _parse_rudder(self, text: str) -> float | None:
        if not self._contains_any(text, self.RUDDER_KEYWORDS):
            return None
        if any(k in text for k in ("左舵", "向左", "yaw left")):
            return -0.35
        if any(k in text for k in ("右舵", "向右", "yaw right")):
            return 0.35
        value = self._extract_number_near_keywords(text, self.RUDDER_KEYWORDS)
        return None if value is None else max(min(value, 1.0), -1.0)

    def _parse_speedbrake(self, text: str) -> float | None:
        if not self._contains_any(text, self.SPEEDBRAKE_KEYWORDS):
            return None
        if any(k in text for k in ("收回", "收起", "retract", "stow")):
            return 0.0
        if any(k in text for k in ("放出", "展开", "deploy", "extend")):
            return 1.0
        value = self._extract_number_near_keywords(text, self.SPEEDBRAKE_KEYWORDS)
        return None if value is None else max(min(value, 1.5), -0.5)

    def _parse_flaps(self, text: str) -> float | None:
        if not self._contains_any(text, self.FLAPS_KEYWORDS):
            return None
        if any(k in text for k in ("收襟翼", "襟翼收起", "flaps up", "retract flaps", "flaps 0", "0襟翼")):
            return 0.0
        if any(k in text for k in ("全襟翼", "最大襟翼", "full flaps")):
            return 1.0
        return self._extract_number_near_keywords(text, self.FLAPS_KEYWORDS)

    def _parse_gear(self, text: str) -> bool | None:
        if not self._contains_any(text, self.GEAR_KEYWORDS):
            return None
        if any(k in text for k in ("放下", "下放", "伸出", "down", "extend", "deploy")):
            return True
        if any(k in text for k in ("收起", "收上", "retract", "up")):
            return False
        return None

    def _parse_release_brakes(self, text: str) -> bool:
        return self._contains_any(text, self.BRAKE_KEYWORDS) and any(k in text for k in ("release", "松刹", "松开", "释放", "放开", "解除", "brake off"))

    def _parse_target_pitch_deg(self, text: str) -> float | None:
        pitch_intent = ("仰角" in text) or ("俯仰角" in text) or ("俯角" in text) or ("pitch angle" in text)
        has_pitch = self._contains_any(text, self.PITCH_KEYWORDS) or pitch_intent
        if not has_pitch:
            return None

        # Prefer explicit degree expressions first.
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:deg|degree|degrees|°|度)", text)
        if m:
            value = float(m.group(1))
            if "俯角" in text and value >= 0:
                value = -abs(value)
            if "仰角" in text and value <= 0:
                value = abs(value)
            return max(-15.0, min(20.0, value))

        if pitch_intent:
            m2 = (
                re.search(r"仰角\s*([+-]?\d+(?:\.\d+)?)", text)
                or re.search(r"俯仰角\s*([+-]?\d+(?:\.\d+)?)", text)
                or re.search(r"俯角\s*([+-]?\d+(?:\.\d+)?)", text)
            )
            if m2:
                value = float(m2.group(1))
                if "俯角" in text and value >= 0:
                    value = -abs(value)
                if "仰角" in text and value <= 0:
                    value = abs(value)
                return max(-15.0, min(20.0, value))
        return None

    def _parse_target_heading_deg(self, text: str) -> float | None:
        if not text:
            return None

        for token, heading in self.CARDINAL_TO_HEADING.items():
            if token in text:
                return heading

        if any(k in text for k in self.HEADING_KEYWORDS):
            m = re.search(r"(?:heading|航向|航向角)\s*[:：=]?\s*(-?\d+(?:\.\d+)?)", text)
            if m:
                return float(m.group(1)) % 360.0
        return None

    def _parse_relative_heading_delta_deg(self, text: str) -> float | None:
        if not text:
            return None
        left = any(token in text for token in ("左", "left", "port"))
        right = any(token in text for token in ("右", "right", "starboard"))
        turn_intent = any(token in text for token in ("偏转", "转", "转向", "航向", "heading", "turn", "bank"))
        if not turn_intent or left == right:
            return None
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|度|deg|degree|degrees)?", text)
        if not match:
            return None
        value = min(45.0, max(1.0, float(match.group(1))))
        return -value if left else value

    def _target_heading_from_relative_delta(self, delta_deg: float) -> float | None:
        state_result = self.tools.execute("get_flight_state", {})
        if not state_result.get("ok"):
            return None
        latest = ((state_result.get("state") or {}).get("latest") or {})
        current = latest.get("heading_true_deg")
        if not isinstance(current, (int, float)):
            return None
        return (float(current) + float(delta_deg)) % 360.0

    @staticmethod
    def _fmt_number(value: Any, *, decimals: int = 2, fallback: str = "-") -> str:
        if value is None:
            return fallback
        try:
            number = float(value)
        except Exception:
            return str(value)
        if decimals <= 0:
            return str(int(round(number)))
        text = f"{number:.{decimals}f}"
        return text.rstrip("0").rstrip(".")

    @staticmethod
    def _summarize_target_result(name: str, result: dict[str, Any], *, lang: str = "zh") -> str:
        ok = bool(result.get("ok"))
        if name == "set_target_pitch_deg":
            target_text = FastCommandRouter._fmt_number(result.get("target_pitch_deg"), decimals=1)
            final_text = FastCommandRouter._fmt_number(result.get("final_pitch_deg"), decimals=1)
            if lang == "en":
                return (
                    f"Pitch target reached: target {target_text} degrees, current {final_text} degrees."
                    if ok
                    else f"Pitch target not reached in time: target {target_text} degrees, current {final_text} degrees."
                )
            return (
                f"仰角目标已完成：目标 {target_text} 度，当前约 {final_text} 度。"
                if ok
                else f"仰角目标未在时限内收敛：目标 {target_text} 度，当前约 {final_text} 度。"
            )
        if name == "turn_to_heading":
            target_text = FastCommandRouter._fmt_number(result.get("target_heading_deg"), decimals=0)
            final_text = FastCommandRouter._fmt_number(result.get("final_heading_deg"), decimals=0)
            if lang == "en":
                return (
                    f"Heading target reached: target {target_text} degrees, current heading about {final_text} degrees."
                    if ok
                    else f"Heading target not reached in time: target {target_text} degrees, current heading about {final_text} degrees."
                )
            return (
                f"航向目标已完成：目标 {target_text} 度，当前约 {final_text} 度。"
                if ok
                else f"航向目标未在时限内收敛：目标 {target_text} 度，当前约 {final_text} 度。"
            )
        return f"{name} executed." if lang == "en" else f"{name} 已执行。"

    def _format_requested_state_summary(
        self,
        result: dict[str, Any],
        query_text: str,
        *,
        lang: str,
        requested_fields: tuple[str, ...] = (),
    ) -> tuple[str, str] | None:
        state = result.get("state") or {}
        latest = state.get("latest") or {}
        navigation = state.get("navigation")
        if not isinstance(navigation, dict):
            navigation = build_navigation_context(latest)
        navigation_reply = format_navigation_query(
            navigation,
            requested_fields,
            lang=lang,
        )
        if navigation_reply is not None:
            return navigation_reply, navigation_reply[:120]
        metric_specs = (
            ("altitude_ft", ("高度", "海拔", "altitude", "height"), "高度", "altitude", "英尺", "feet", "number"),
            ("airspeed_kts", ("空速", "airspeed"), "空速", "airspeed", "节", "knots", "number"),
            ("ground_speed_kts", ("地速", "ground speed"), "地速", "ground speed", "节", "knots", "number"),
            (
                "vertical_speed_fpm",
                ("升降率", "垂直速度", "vertical speed"),
                "升降率",
                "vertical speed",
                "英尺每分钟",
                "feet per minute",
                "number",
            ),
            ("heading_true_deg", ("航向", "heading"), "航向", "heading", "度", "degrees", "number"),
            ("pitch_deg", ("俯仰", "仰角", "pitch"), "俯仰角", "pitch", "度", "degrees", "number"),
            ("roll_deg", ("横滚", "坡度", "roll", "bank"), "横滚角", "bank angle", "度", "degrees", "number"),
            ("throttle_cmd", ("油门位置", "油门状态", "throttle position", "throttle setting"), "油门", "throttle", "%", "%", "ratio"),
            ("flaps_ratio", ("襟翼位置", "襟翼状态", "flap position", "flaps position"), "襟翼", "flaps", "%", "%", "ratio"),
            ("gear_ratio", ("起落架状态", "gear status", "gear position"), "起落架", "landing gear", "", "", "gear"),
        )
        requested = set(requested_fields)
        selected = [
            spec
            for spec in metric_specs
            if spec[0] in requested or any(keyword in query_text for keyword in spec[1])
        ]
        if not selected:
            return None
        parts: list[str] = []
        for state_field, _keywords, zh_label, en_label, zh_unit, en_unit, value_kind in selected:
            value = latest.get(state_field)
            if not isinstance(value, (int, float)):
                continue
            if value_kind == "gear":
                if float(value) >= 0.95:
                    rendered = "down" if lang == "en" else "放下"
                elif float(value) <= 0.05:
                    rendered = "up" if lang == "en" else "收起"
                else:
                    rendered = "in transit" if lang == "en" else "收放中"
                parts.append(f"{en_label} {rendered}" if lang == "en" else f"{zh_label}{rendered}")
                continue
            display_value = float(value) * 100.0 if value_kind == "ratio" else float(value)
            rounded = self._fmt_number(display_value, decimals=0)
            if lang == "en":
                parts.append(f"{en_label} about {rounded} {en_unit}")
            else:
                parts.append(f"{zh_label}约{rounded}{zh_unit}")
        if not parts:
            return None
        reply = (
            "Current " + ", ".join(parts) + "."
            if lang == "en"
            else "当前" + "，".join(parts) + "。"
        )
        return reply, reply[:120]

    def _format_state_summary(
        self,
        result: dict[str, Any],
        *,
        lang: str = "zh",
        query_text: str = "",
        requested_fields: tuple[str, ...] = (),
    ) -> tuple[str, str]:
        requested = self._format_requested_state_summary(
            result,
            query_text,
            lang=lang,
            requested_fields=requested_fields,
        )
        if requested is not None:
            return requested
        state = result.get("state") or {}
        latest = state.get("latest") or {}
        risks = state.get("risks") or []
        phase = str(state.get("phase") or "unknown")
        confidence = float(state.get("confidence") or 0.0)
        airspeed = self._fmt_number(latest.get("airspeed_kts"), decimals=0)
        altitude = self._fmt_number(latest.get("altitude_ft"), decimals=0)
        vertical_speed = self._fmt_number(latest.get("vertical_speed_fpm"), decimals=0)
        if lang == "en":
            risk_text = "no obvious risk" if not risks else "; ".join(map(str, risks))
            reply = (
                f"Phase: {phase} | Confidence: {confidence:.2f} | "
                f"Airspeed: {airspeed} kt | Altitude: {altitude} ft | "
                f"Vertical speed: {vertical_speed} fpm | Risks: {risk_text}"
            )
            return reply, f"{phase} | {risk_text}"[:120]
        risk_text = "无明显风险" if not risks else "；".join(map(str, risks))
        reply = (
            f"阶段：{phase} | 置信度：{confidence:.2f} | "
            f"空速：{airspeed} kt | 高度：{altitude} ft | "
            f"升降率：{vertical_speed} fpm | 风险：{risk_text}"
        )
        return reply, f"{phase} | {risk_text}"[:120]

    def _action_mode(self, action_name: str) -> str:
        policy = self.policy.action_policies.get(action_name)
        return policy.mode if policy is not None else "llm"

    def _build_gate_context(self) -> dict[str, Any] | None:
        state_result = self.tools.execute("get_flight_state", {})
        if not state_result.get("ok"):
            return None
        state = state_result.get("state") or {}
        return {
            "phase": str(state.get("phase") or ""),
            "risks": [str(r) for r in (state.get("risks") or [])],
            "latest": state.get("latest") or {},
        }

    def _check_fast_gate_for_targets(
        self,
        *,
        target_pitch: float | None,
        target_heading: float | None,
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        ctx = self._build_gate_context()
        if ctx is None:
            return False, "state_unavailable_for_fast_gate", None

        phase = ctx["phase"]
        risks = ctx["risks"]
        if phase in set(self.policy.blocked_phases_for_fast_control):
            return False, f"phase_blocked:{phase}", ctx
        blocked_risks = set(self.policy.blocked_risks_for_fast_control)
        hit_risk = next((r for r in risks if r in blocked_risks), None)
        if hit_risk is not None:
            return False, f"risk_blocked:{hit_risk}", ctx

        latest = ctx.get("latest") or {}
        if target_pitch is not None:
            if abs(float(target_pitch)) > float(self.policy.max_abs_target_pitch_deg_fast):
                return False, "target_pitch_too_large_for_fast_path", ctx

        if target_heading is not None:
            cur_heading = latest.get("heading_true_deg")
            if isinstance(cur_heading, (int, float)):
                heading_delta = abs(self.tools._heading_error(float(target_heading), float(cur_heading)))
                if heading_delta > float(self.policy.max_heading_delta_deg_fast):
                    return False, "heading_delta_too_large_for_fast_path", ctx

        return True, None, ctx

    def _gate_reason_text(self, reason: str | None, *, lang: str) -> str:
        if not reason:
            return "Deferred to the slow backend path." if lang == "en" else "已转慢路径处理。"
        key = reason.split(":", 1)[0]
        if lang == "en":
            mapping = {
                "state_unavailable_for_fast_gate": "Deferred to the slow backend path: state is unavailable.",
                "phase_blocked": "Deferred to the slow backend path: current phase is not allowed for fast control.",
                "risk_blocked": "Deferred to the slow backend path: current risk requires slower handling.",
                "target_pitch_too_large_for_fast_path": "Deferred to the slow backend path: pitch target exceeds the fast-path limit.",
                "heading_delta_too_large_for_fast_path": "Deferred to the slow backend path: heading change exceeds the fast-path limit.",
            }
            return mapping.get(key, f"Deferred to the slow backend path: {reason}")
        mapping = {
            "state_unavailable_for_fast_gate": "状态不可用，已转慢路径处理。",
            "phase_blocked": "当前阶段不允许快路径控制，已转慢路径处理。",
            "risk_blocked": "当前风险不允许快路径控制，已转慢路径处理。",
            "target_pitch_too_large_for_fast_path": "目标仰角超出快路径阈值，已转慢路径处理。",
            "heading_delta_too_large_for_fast_path": "航向变化超出快路径阈值，已转慢路径处理。",
        }
        return mapping.get(key, f"已转慢路径处理：{reason}")

    def route(
        self,
        prompt: str,
        *,
        lang: str = "zh",
        analysis: UtteranceAnalysis | None = None,
    ) -> FastPathDecision | None:
        text = self._normalize(prompt)
        if not text:
            return None
        current_task = self.tools.control_runtime.current_task()
        analysis = analysis or analyze_utterance(
            prompt,
            has_active_task=current_task is not None,
            additional_state_query_terms=self.policy.state_query_keywords,
        )
        if analysis.is_explanatory_only:
            return None

        cancel_result = self.tools.handle_control_cancel_command(prompt, analysis=analysis)
        if cancel_result is not None:
            reply = "Co-pilot control stopped." if lang == "en" else "已停止副驾驶控制。"
            return FastPathDecision(
                handled=True,
                kind="control_cancel",
                immediate_reply=reply,
                overlay=reply,
                run_slow=False,
                tool_result=cancel_result,
                ui_summary=reply,
            )

        target_ops: list[tuple[str, dict[str, Any]]] = []
        target_pitch = self._parse_target_pitch_deg(text) if analysis.requests_control else None
        if target_pitch is not None and self._action_mode("set_target_pitch_deg") == "direct":
            target_ops.append(("set_target_pitch_deg", {"value": target_pitch}))
        target_heading = self._parse_target_heading_deg(text) if analysis.requests_control else None
        relative_heading_delta = self._parse_relative_heading_delta_deg(text) if analysis.requests_control else None
        if target_heading is None and relative_heading_delta is not None:
            target_heading = self._target_heading_from_relative_delta(relative_heading_delta)
        if target_heading is not None and self._action_mode("turn_to_heading") == "direct":
            heading_args: dict[str, Any] = {"heading_deg": target_heading}
            if relative_heading_delta is not None:
                heading_args["relative_delta_deg"] = relative_heading_delta
            target_ops.append(("turn_to_heading", heading_args))
        if target_ops:
            if not self.tools.legacy_control_enabled:
                summary = (
                    "Control request accepted for sequence planning."
                    if lang == "en"
                    else "已接收控制请求，正在生成协同机动计划。"
                )
                return FastPathDecision(
                    handled=True,
                    kind="control_sequence_defer",
                    immediate_reply=summary,
                    overlay=summary[:120],
                    run_slow=True,
                    tool_result={"deferred_to": self.tools.control_tool_name},
                    ui_summary=summary,
                )
            gate_ok, gate_reason, gate_ctx = self._check_fast_gate_for_targets(target_pitch=target_pitch, target_heading=target_heading)
            if not gate_ok:
                summary = self._gate_reason_text(gate_reason, lang=lang)
                return FastPathDecision(
                    handled=True,
                    kind="fast_gate_defer",
                    immediate_reply=summary,
                    overlay=summary[:120],
                    run_slow=True,
                    tool_result={"gate_reason": gate_reason, "gate_context": gate_ctx},
                    ui_summary=summary,
                )
            results: list[dict[str, Any]] = []
            summaries: list[str] = []
            for tool_name, args in target_ops:
                result = self.tools.execute(tool_name, args)
                results.append({"tool": tool_name, "result": result})
                summaries.append(self._summarize_target_result(tool_name, result, lang=lang))
            all_ok = all(bool(item["result"].get("ok")) for item in results)
            reply = " ".join(summaries)
            overlay = " ".join(summaries)[:120]
            kind = "fast_target_control" if all_ok else "fast_target_control_partial"
            return FastPathDecision(True, kind, reply, overlay, False, {"results": results}, reply)

        if analysis.is_pure_state_query:
            result = self.tools.execute("get_flight_state", {})
            if not result.get("ok"):
                error = result.get("error", "unknown_error")
                if lang == "en":
                    reply = f"Current flight state read failed: {error}."
                    overlay = "state read failed"
                else:
                    reply = f"当前状态读取失败：{error}。"
                    overlay = "状态读取失败"
                return FastPathDecision(True, "state_query_failed", reply, overlay, False, result, reply)
            reply, overlay = self._format_state_summary(
                result,
                lang=lang,
                query_text=text,
                requested_fields=analysis.state_fields,
            )
            return FastPathDecision(True, "state_query", reply, overlay, False, result, reply)

        actions: list[Action] = []
        deferred_control_detected = False
        parsers = [
            ("set_throttle", ActionType.SET_THROTTLE, self._parse_throttle(text)),
            ("set_roll_cmd", ActionType.SET_ROLL_CMD, self._parse_roll(text)),
            ("set_pitch_cmd", ActionType.SET_PITCH_CMD, self._parse_pitch(text)),
            ("set_rudder_cmd", ActionType.SET_RUDDER_CMD, self._parse_rudder(text)),
            ("set_speedbrake", ActionType.SET_SPEEDBRAKE, self._parse_speedbrake(text)),
            ("set_flaps", ActionType.SET_FLAPS, self._parse_flaps(text)),
        ]
        for key, a_type, value in parsers:
            if value is None:
                continue
            if self._action_mode(key) == "direct":
                actions.append(Action(type=a_type, value=value, reason="fast_rule"))
            else:
                deferred_control_detected = True
        gear = self._parse_gear(text)
        if gear is not None:
            if self._action_mode("set_gear") == "direct":
                actions.append(Action(type=ActionType.SET_GEAR, value=1 if gear else 0, reason="fast_rule"))
            else:
                deferred_control_detected = True
        if self._parse_release_brakes(text) and self._action_mode("release_brakes") == "direct":
            actions.append(Action(type=ActionType.RELEASE_BRAKES, value=0, reason="fast_rule"))
        if not actions:
            if deferred_control_detected or analysis.requests_control:
                summary = (
                    "Roger. Generating the continuous control plan now."
                    if lang == "en"
                    else "收到，正在生成连续控制计划。"
                )
                return FastPathDecision(
                    handled=True,
                    kind="control_sequence_defer",
                    immediate_reply=summary,
                    overlay=summary[:120],
                    run_slow=True,
                    tool_result={"deferred_to": self.tools.control_tool_name},
                    ui_summary=summary,
                )
            return None

        if not self.tools.legacy_control_enabled:
            summary = (
                "Roger. Generating the continuous control plan now."
                if lang == "en"
                else "收到，正在生成连续控制计划。"
            )
            return FastPathDecision(
                handled=True,
                kind="control_sequence_defer",
                immediate_reply=summary,
                overlay=summary[:120],
                run_slow=True,
                tool_result={"deferred_to": self.tools.control_tool_name},
                ui_summary=summary,
            )

        result = self.tools.execute_plan(ActionPlan(requested_by="fast_rule", mode=ControlMode.ASSISTED, actions=actions))
        if not result.get("ok"):
            violations = result.get("guard_violations") or []
            msg = "; ".join(map(str, violations)) if violations else str(result.get("error") or "execution_failed")
            if lang == "en":
                reply = f"Command blocked: {msg}."
                overlay = "command blocked"
            else:
                reply = f"已阻止执行：{msg}。"
                overlay = "命令已阻止"
            return FastPathDecision(True, "fast_blocked", reply, overlay, False, result, reply)

        action_texts: list[str] = []
        for action in actions:
            if action.type == ActionType.SET_THROTTLE:
                action_texts.append(("Throttle " if lang == "en" else "油门 ") + self._format_ratio(float(action.value)))
            elif action.type == ActionType.SET_ROLL_CMD:
                action_texts.append(("Roll " if lang == "en" else "横滚 ") + f"{float(action.value):+.2f}")
            elif action.type == ActionType.SET_PITCH_CMD:
                action_texts.append(("Pitch " if lang == "en" else "俯仰 ") + f"{float(action.value):+.2f}")
            elif action.type == ActionType.SET_RUDDER_CMD:
                action_texts.append(("Rudder " if lang == "en" else "方向舵 ") + f"{float(action.value):+.2f}")
            elif action.type == ActionType.SET_SPEEDBRAKE:
                action_texts.append(("Speedbrake " if lang == "en" else "减速板 ") + f"{float(action.value):+.2f}")
            elif action.type == ActionType.SET_FLAPS:
                action_texts.append(("Flaps " if lang == "en" else "襟翼 ") + self._format_ratio(float(action.value)))
            elif action.type == ActionType.SET_GEAR:
                if lang == "en":
                    action_texts.append("Gear down" if int(action.value or 0) == 1 else "Gear up")
                else:
                    action_texts.append("起落架放下" if int(action.value or 0) == 1 else "起落架收起")
            elif action.type == ActionType.RELEASE_BRAKES:
                action_texts.append("Brakes released" if lang == "en" else "刹车已释放")
        reply = ("Executed: " if lang == "en" else "已执行：") + "; ".join(action_texts) + ("." if lang == "en" else "。")
        return FastPathDecision(True, "fast_control", reply, "; ".join(action_texts)[:120], True, result, reply)
