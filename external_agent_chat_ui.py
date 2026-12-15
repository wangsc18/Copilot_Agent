from __future__ import annotations

"""Main desktop console for the X-Plane Co-Pilot.

This module owns the end-to-end product flow:
- Tkinter UI and operator-visible chat history.
- Fast rule-based routing for low-latency state/control requests.
- Slow LLM tool loop for complex tasks.
- Voice ASR final dispatch and backend-authoritative TTS playback.

Design boundary: Doubao/voice providers are treated as a voice gateway.
The backend agent remains the authority for flight facts, risk analysis,
tool calls, and control execution.
"""

import json
import os
import queue
import re
import socket
import threading
import time
import tkinter as tk
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tkinter import ttk
from typing import Any

from agent_core.agent_tools import (
    AgentToolBridge,
    ChatState,
    FastCommandRouter,
    FastPathDecision,
    _load_fast_path_policy,
    load_fast_path_policy,
    parse_agent_payload,
    parse_tool_arguments_object,
)
from agent_core.aircraft_profile import AircraftProfile, load_aircraft_profile
from agent_core.background_tools import BackgroundToolJob
from agent_core.control_sequence import CONTROL_SEQUENCE_SEMANTICS_PROMPT
from agent_core.control_sequence_runtime import ControlSequenceRuntimeEvent
from agent_core.copilot_guard_executor import ActionExecutor, ActionGuard
from agent_core.copilot_situation import SituationInferenceEngine
from agent_core.copilot_state_monitor import FlightStateMonitor
from agent_core.domain_knowledge import load_reference_pack, reference_messages
from agent_core.jev_control import GOAL_PLANNER_PROMPT, parse_jev_goal
from agent_core.jev_router import JevInteractionRouter, JevRoutingDecision, ROUTES, ROUTE_INSTRUCTIONS, TASK_UPDATES
from agent_core.interaction_domain import INTERACTION_PROMPT, compact_model_context
from agent_core.xplane_interaction import XPLANE_DOMAIN, dispatch_xplane_interaction
from agent_core.semantic_watchdog import SemanticWatchdog
from agent_core.proactive_speech import (SPEAK_SCHEMA, RECENT_DIALOGUE_MESSAGES, CommunicationMemory,
                                        TARGET_TOOL, SupervisionBrief, parse_targets,
                                        check_speech_grounding, read_speech_choice, target_tool_schema)
from agent_core.initial_response import InitialResponseLibrary, execution_reference
from agent_core.exception_response import (EXCEPTION_TOOL, exception_prompt, exception_tool_schema,
                                           parse_exception_response)
from agent_core.run_log import AgentRunLog
from agent_core.navigation_context import compact_navigation_status
from agent_core.proactive_watchdog import (
    ProactiveEvent,
    ProactiveWatchdog,
    ProactiveWatchdogConfig,
)
from agent_core.sop_policy import load_sop_policy
from agent_core.sop_workflow import SopWorkflowEngine, load_sop_workflow
from agent_core.utterance_analysis import UtteranceAnalysis, analyze_utterance
from voice_agent import (
    VoiceConfig,
    VoiceEventType,
    VoiceOrchestrator,
    select_and_start_voice_session,
)

DEFAULT_CONTROL_PLANNER_MAX_TOKENS = 1600
MAX_CONTROL_PLANNER_MAX_TOKENS = 3200
CONTROL_PLANNER_TRUNCATION_RETRY_MULTIPLIER = 2
DEFAULT_CONTROL_PLANNER_TIMEOUT_S = 20.0
MAX_CONTROL_PLANNER_TIMEOUT_S = 20.0


def _is_likely_truncated_tool_json(
    argument_text: str,
    error: Exception,
    finish_reason: str | None,
) -> bool:
    """Identify incomplete provider output without treating general bad JSON as truncation."""

    if finish_reason == "length":
        return True
    if not isinstance(error, json.JSONDecodeError):
        return False
    stripped = argument_text.rstrip()
    if error.pos >= len(stripped):
        return True
    return error.msg.startswith("Unterminated string")


def _compact_control_planner_state_context(
    state_context: dict[str, Any],
) -> dict[str, Any]:
    """Keep one semantic navigation copy and only control-relevant summary fields."""

    summary = state_context.get("summary")
    compact_summary = None
    if isinstance(summary, dict):
        compact_summary = summary if summary.get("schema_version") == 2 else {
            key: summary[key]
            for key in ("token", "jumps", "navigation_trend", "window_s")
            if summary.get(key) is not None
        }
    compact = {
        "phase": state_context.get("phase"),
        "risks": state_context.get("risks"),
        "summary": compact_summary,
        "latest": state_context.get("latest"),
        "navigation": state_context.get("navigation"),
    }
    control = state_context.get("control") or {}
    if control.get("backend") == "jev_control":
        compact["jev_progress"] = {
            key: control.get(key) for key in (
                "current_tactic", "last_decision", "recent_decisions", "reason",
                "low_level", "controller", "autopilot", "autopilot_command",
                "effective_autopilot_command", "local_controller", "command_confirmed",
                "skill_stage", "stage_revision", "handoff_pending", "skill_feedback",
                "transition_holds", "execution_status", "request_id", "intervention")
        }
    return compact


@dataclass(frozen=True)
class VoiceIntentDecision:
    """Classification result for one stable ASR final transcript."""

    intent: str
    confidence: float
    reason: str
    source: str = "rule"


def _log_dialogue(role: str, text: str, source: str = "chat") -> None:
    # 数据采集钩子：DATA_COLLECTION 未启用时零开销。采集异常不得影响主流程。
    try:
        from agent_core.data_collector import get_collector

        collector = get_collector()
        if collector is not None:
            collector.log_dialogue(role, text, source=source)
    except Exception:
        pass


def _parse_strict_agent_payload(text: str) -> tuple[str, str] | None:
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict):
        return None
    reply = value.get("reply")
    overlay = value.get("overlay")
    if not isinstance(reply, str) or not reply.strip():
        return None
    reply = reply.strip()
    # An optional display summary must not discard a valid spoken answer.
    overlay = overlay.strip() if isinstance(overlay, str) and overlay.strip() else reply
    reply_limit = 120 if re.search(r"[\u3400-\u9fff]", reply) else 240
    if len(reply) > reply_limit:
        return None
    return reply, overlay[:90]


class ExternalAgentChatApp:
    def __init__(
        self,
        *,
        model: str = "deepseek-v4-flash",
        plugin_host: str = "127.0.0.1",
        plugin_port: int = 49120,
        xp_host: str = "127.0.0.1",
        xp_port: int = 49009,
    ) -> None:
        self._configure_dpi_awareness()

        # OPENAI_MODEL env 覆盖构造默认；为将来切到本地微调模型留入口
        self.model = os.getenv("OPENAI_MODEL") or model
        self._control_planner_max_tokens = max(
            512,
            min(
                int(
                    os.getenv(
                        "CONTROL_PLANNER_MAX_TOKENS",
                        str(DEFAULT_CONTROL_PLANNER_MAX_TOKENS),
                    )
                ),
                MAX_CONTROL_PLANNER_MAX_TOKENS,
            ),
        )
        self._control_planner_retry_on_truncation = os.getenv(
            "CONTROL_PLANNER_RETRY_ON_TRUNCATION",
            "true",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._control_planner_timeout_s = max(
            1.0,
            min(
                float(
                    os.getenv(
                        "CONTROL_PLANNER_TIMEOUT_S",
                        str(DEFAULT_CONTROL_PLANNER_TIMEOUT_S),
                    )
                ),
                MAX_CONTROL_PLANNER_TIMEOUT_S,
            ),
        )
        self._control_replan_timeout_s = max(1.0, min(float(os.getenv("CONTROL_REPLAN_TIMEOUT_S", "2.5")), 4.0))
        self._chat_max_tokens = max(128, min(int(os.getenv("CHAT_MAX_TOKENS", "400")), 800))
        self._chat_timeout_s = max(1.0, min(float(os.getenv("CHAT_TIMEOUT_S", "6.0")), 20.0))
        thinking_mode = (os.getenv("DEEPSEEK_THINKING_MODE") or "disabled").strip().lower()
        self._deepseek_thinking_mode = thinking_mode if thinking_mode in {"enabled", "disabled"} else "disabled"
        self.voice_config = VoiceConfig.from_env()
        self.voice = VoiceOrchestrator(self.voice_config)
        self.voice_session = None
        self.voice_ui_running = False
        self._voice_ptt_pressed = False
        self._voice_settings_window: tk.Toplevel | None = None
        self._hotkey_listener = None
        self._tk_ptt_key_bound = ""
        self._voice_partial_rendered = ""
        self._voice_final_seen = ""
        self._voice_final_seen_role = ""
        self._voice_agent_partial_last = ""
        self._voice_agent_partial_last_emit = ""
        self._voice_agent_partial_buffer = ""
        self._voice_agent_partial_flushed = ""
        self._voice_pilot_partial_last = ""
        self._voice_pilot_partial_last_emit = ""
        self._voice_pilot_final_last_handled = ""
        self._voice_auto_submit_enabled = True
        self._show_backend_agent_reply = False
        self._show_backend_reply_for_voice_tasks = True
        self._voice_agent_call_mode = (os.getenv("VOICE_AGENT_CALL_MODE") or "always").strip().lower()
        self._voice_intent_llm_fallback = os.getenv("VOICE_INTENT_LLM_FALLBACK", "false").strip().lower() in {"1", "true", "yes", "on"}
        self._voice_intent_llm_threshold = float(os.getenv("VOICE_INTENT_LLM_THRESHOLD", "0.55") or "0.55")
        self._voice_transcript_from_model_capable = True
        self._voice_playback_text_last = ""
        self.workflow_stage_var: tk.StringVar | None = None
        self.workflow_step_var: tk.StringVar | None = None
        self.workflow_next_var: tk.StringVar | None = None
        self._pending_voice_prompts: queue.Queue[str] = queue.Queue(maxsize=16)
        self._strategy_lock = threading.Lock()
        self._strategy_version = 0
        self._strategy_updated_at = 0.0
        self._strategy_delta: dict[str, Any] = {}
        self._stop_strategy = threading.Event()
        self.state = ChatState()
        self.supervision = SupervisionBrief()
        self.communication = CommunicationMemory()
        self.client = self._init_openai_client()
        self.plugin_host = plugin_host
        self.plugin_port = plugin_port
        self.monitor = FlightStateMonitor.from_env(
            xp_host=xp_host,
            xp_port=xp_port,
            timeout_ms=1000,
        )
        print(
            "[state_monitor_config] "
            f"live_hz={self.monitor.sample_hz:g} "
            f"collection_hz={self.monitor.collection_hz:g}",
            flush=True,
        )
        base_dir = Path(__file__).resolve().parent
        self.aircraft_profile = load_aircraft_profile(
            base_dir,
            (os.getenv("COPILOT_AIRCRAFT_PROFILE") or "xp11-default-c172sp-v1").strip(),
        )
        self.situation_engine = SituationInferenceEngine(profile=self.aircraft_profile)
        self.sop_policy = load_sop_policy(base_dir)
        self.domain_knowledge = None
        if os.getenv("COPILOT_DOMAIN_KNOWLEDGE", "true").strip().lower() in {"1", "true", "yes", "on"}:
            knowledge_path = Path(os.getenv("COPILOT_DOMAIN_KNOWLEDGE_PATH",
                                          "config/domain_knowledge/c172_systems.json"))
            self.domain_knowledge = load_reference_pack(base_dir / knowledge_path)
        self.sop_workflow = load_sop_workflow(base_dir)
        self.workflow_engine = SopWorkflowEngine(self.sop_workflow)
        self.guard = ActionGuard(sop_policy=self.sop_policy)
        axis_cfg = Path(__file__).resolve().parent / "control_axis_config.json"
        self.executor = ActionExecutor.from_axis_config(
            xp_host=xp_host,
            xp_port=xp_port,
            timeout_ms=1000,
            config_path=axis_cfg,
        )
        self.fast_policy = load_fast_path_policy(base_dir)
        self.tools = AgentToolBridge(
            monitor=self.monitor,
            situation_engine=self.situation_engine,
            guard=self.guard,
            executor=self.executor,
            workflow_engine=self.workflow_engine,
            aircraft_profile=self.aircraft_profile,
        )
        self.control_replan_events: queue.Queue[ControlSequenceRuntimeEvent] = queue.Queue(maxsize=16)
        self._control_replan_seen: set[tuple[str, str, str]] = set()
        self._control_replan_lock = threading.Lock()
        self._control_replan_inflight = False
        self.tools.control_runtime.add_event_listener(self._on_control_sequence_event)
        self.fast_router = FastCommandRouter(self.tools, policy=self.fast_policy)
        interaction_mode = os.getenv(
            "COPILOT_INTERACTION_ROUTER",
            "jev" if self.tools.control_backend.value == "jev_control" else "legacy",
        ).strip().lower()
        if interaction_mode not in {"jev", "legacy"}:
            raise ValueError("COPILOT_INTERACTION_ROUTER must be jev or legacy")
        self.jev_router = JevInteractionRouter(domain=XPLANE_DOMAIN) if interaction_mode == "jev" else None
        self.partner_observer = None
        if os.getenv("COPILOT_QWEN_OBSERVER", "0").strip().lower() in {"1", "true", "yes", "on"}:
            try:
                from agent_core.partner_observer import PartnerObserver
                self.partner_observer = PartnerObserver(self.monitor.get_partner_window, self._log_terminal)
                self.monitor.enable_partner_sampling()
            except Exception as exc:
                self._log_terminal(f"[qwen_observer] disabled: {type(exc).__name__}: {exc}")
        self.monitor.start()
        self.tools.start()
        self.proactive_events: queue.Queue[ProactiveEvent] = queue.Queue(maxsize=64)
        self.proactive_watchdog = ProactiveWatchdog(
            monitor=self.monitor,
            situation_engine=self.situation_engine,
            on_event=self._enqueue_proactive_event,
            config=ProactiveWatchdogConfig(),
        )
        if self.jev_router is not None:
            self.initial_response_library = None
            if (getattr(self.tools.control_runtime, "supports_skill_policy", False)
                    and os.getenv("JEV_INITIAL_RESPONSES", "true").strip().lower() in {"1", "true", "yes", "on"}
                    and os.getenv("JEV_EXCEPTION_CONTROL", "1").strip().lower() in {"1", "true", "yes", "on"}):
                path = Path(os.getenv("JEV_INITIAL_RESPONSE_PATH", "config/initial_responses/c172.json"))
                if not path.is_absolute():
                    path = Path(__file__).resolve().parent / path
                self.initial_response_library = InitialResponseLibrary(path)
                self._log_terminal("[initial_response_library] " + json.dumps({
                    "path": str(path), "policies": list(self.initial_response_library.policies)}, ensure_ascii=False))
            self.proactive_watchdog = SemanticWatchdog(
                read_context=self._proactive_context,
                on_event=self._enqueue_semantic_attention, log=self._log_terminal, domain=XPLANE_DOMAIN,
                poll_hz=float(os.getenv("JEV_ATTENTION_HZ", "1.0")),
                response_options=(self.initial_response_library.options if self.initial_response_library else None),
                on_response=(self._apply_initial_response if self.initial_response_library else None),
            )
        self.proactive_watchdog.start()
        self._stop_background = threading.Event()
        self._proactive_thread = threading.Thread(target=self._run_proactive_worker, daemon=True, name="proactive_worker")
        self._proactive_thread.start()
        self._strategy_thread = threading.Thread(target=self._run_strategy_worker, daemon=True, name="voice_strategy_worker")
        self._strategy_thread.start()
        self._bg_summary_lock = threading.Lock()
        self._pending_bg_summaries: list[str] = []

        self.last_plugin_ok_at: float | None = None
        self.last_plugin_error: str | None = None
        self.last_llm_ok_at: float | None = None
        self.last_llm_error: str | None = None
        self.last_llm_latency_ms: int | None = None
        self.llm_inflight = False
        self.fast_inflight = False
        self.proactive_inflight = False
        self.health_widgets: dict[str, dict[str, tk.Label]] = {}
        self.bubble_labels: list[tk.Label] = []

        self.root = tk.Tk()
        self.root.title("X-Plane Co-Pilot Console")
        self.root.geometry("1220x820")
        self.root.minsize(980, 680)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.configure(bg="#EEF3FA")
        for warning in self.sop_policy.warnings:
            self._log_terminal(f"[sop_policy] {warning}")
        for warning in self.sop_workflow.warnings:
            self._log_terminal(f"[sop_workflow] {warning}")
        self._build_menu_bar()
        self._apply_tk_scaling()
        self._init_voice_setting_vars()
        self._sync_voice_env_from_vars()
        self._bind_push_to_talk_keys()

        self._init_styles()
        self._build_ui()
        self._schedule_health_refresh()
        if self.voice_config.enabled:
            try:
                self.voice_session = select_and_start_voice_session(self.voice_config, self.voice, log_fn=self._log_terminal)
                self._log_terminal(
                    "[voice] enabled mode="
                    + self.voice_config.mode
                    + f", sample_rate_hz={self.voice_config.sample_rate_hz}, frame_ms={self.voice_config.frame_ms}"
                    + f", providers={','.join(self.voice_config.providers)}"
                )
            except Exception as exc:
                self._log_terminal(f"[voice] startup failed: {type(exc).__name__}: {exc}")
                if self.voice_config.fallback_text:
                    self._log_terminal("[voice] fallback to text mode is enabled; continue without voice session")
                else:
                    raise
        else:
            self._log_terminal("[voice] disabled; using text-only mode")

        # 背景执行完成回调：仅记录终端日志，不直接插入 UI，避免打断对话连贯性
        self.tools.background._on_complete = self._on_background_tool_complete

    @staticmethod
    def _configure_dpi_awareness() -> None:
        if os.name != "nt":
            return
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            return
        except Exception:
            pass
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    def _apply_tk_scaling(self) -> None:
        try:
            ppi = float(self.root.winfo_fpixels("1i"))
            scaling = max(1.15, min(2.0, ppi / 72.0))
            self.root.tk.call("tk", "scaling", scaling)
        except Exception:
            pass

    def _build_menu_bar(self) -> None:
        menu = tk.Menu(self.root)
        settings_menu = tk.Menu(menu, tearoff=0)
        settings_menu.add_command(label="Voice Engine...", command=self._open_voice_settings)
        settings_menu.add_separator()
        settings_menu.add_command(label="Reload Voice Config", command=self._apply_voice_runtime_settings)
        menu.add_cascade(label="Settings", menu=settings_menu)
        self.root.config(menu=menu)

    def _init_voice_setting_vars(self) -> None:
        self.voice_ui_language_var = tk.StringVar(master=self.root, value=self.voice_config.ui_language)
        self.voice_reply_language_var = tk.StringVar(master=self.root, value=self.voice_config.voice_reply_language)
        self.voice_ptt_key_var = tk.StringVar(master=self.root, value=self.voice_config.ptt_key)
        self.voice_ptt_hint_var = tk.StringVar(master=self.root, value="")
        self.voice_speaker_var = tk.StringVar(master=self.root, value=os.getenv("VOLCENGINE_TTS_SPEAKER", "zh_female_vv_jupiter_bigtts"))
        self.voice_input_mod_var = tk.StringVar(master=self.root, value=os.getenv("DOUBAO_INPUT_MOD", "push_to_talk"))
        self.voice_end_smooth_var = tk.StringVar(master=self.root, value=os.getenv("DOUBAO_END_SMOOTH_MS", "1500"))
        self.voice_custom_vad_var = tk.BooleanVar(
            master=self.root,
            value=(os.getenv("DOUBAO_ENABLE_CUSTOM_VAD", "false").lower() in {"1", "true", "yes", "on"}),
        )
        self.voice_vad_silence_var = tk.StringVar(master=self.root, value=os.getenv("VOICE_VAD_SILENCE_MS", str(self.voice_config.vad_silence_ms)))
        self._refresh_voice_hint_text()

    def _bind_push_to_talk_keys(self) -> None:
        try:
            from pynput import keyboard  # type: ignore

            self._hotkey_listener = keyboard.Listener(
                on_press=self._on_global_key_press,
                on_release=self._on_global_key_release,
            )
            self._hotkey_listener.daemon = True
            self._hotkey_listener.start()
            self._log_terminal("[voice_hotkey] pynput listener started")
        except Exception as exc:
            self._log_terminal(f"[voice_hotkey] pynput unavailable: {type(exc).__name__}: {exc}")
            self._bind_tk_push_to_talk_fallback()

    def _bind_tk_push_to_talk_fallback(self) -> None:
        key = self.voice_ptt_key_var.get().strip().upper() or "F12"
        if self._tk_ptt_key_bound:
            self.root.unbind_all(f"<KeyPress-{self._tk_ptt_key_bound}>")
            self.root.unbind_all(f"<KeyRelease-{self._tk_ptt_key_bound}>")
        self.root.bind_all(f"<KeyPress-{key}>", self._on_push_to_talk_press)
        self.root.bind_all(f"<KeyRelease-{key}>", self._on_push_to_talk_release)
        self._tk_ptt_key_bound = key

    def _on_global_key_press(self, key) -> None:
        if self._is_key_match(key, self.voice_ptt_key_var.get()):
            self.root.after(0, self._on_push_to_talk_press)

    def _on_global_key_release(self, key) -> None:
        if self._is_key_match(key, self.voice_ptt_key_var.get()):
            self.root.after(0, self._on_push_to_talk_release)

    @staticmethod
    def _is_key_match(key, expected: str) -> bool:
        try:
            from pynput import keyboard  # type: ignore

            expected = (expected or "f12").strip().lower()
            if expected.startswith("f") and len(expected) <= 3:
                mapping = {
                    "f8": keyboard.Key.f8,
                    "f9": keyboard.Key.f9,
                    "f10": keyboard.Key.f10,
                    "f11": keyboard.Key.f11,
                    "f12": keyboard.Key.f12,
                    "pause": keyboard.Key.pause,
                }
                return key == mapping.get(expected)
        except Exception:
            return False
        return False

    def _on_push_to_talk_press(self, event=None) -> None:
        if not self.voice_config.enabled or not self._is_push_to_talk_mode():
            return
        if self._voice_ptt_pressed:
            return
        self._voice_ptt_pressed = True
        self._last_voice_input_started = time.monotonic()
        if self.voice_session is not None:
            self.voice_session.set_push_to_talk_pressed(True)
        self._set_status(self.voice_ptt_hint_var.get())

    def _on_push_to_talk_release(self, event=None) -> None:
        if not self.voice_config.enabled or not self._is_push_to_talk_mode():
            return
        if not self._voice_ptt_pressed:
            return
        self._voice_ptt_pressed = False
        if self.voice_session is not None:
            self.voice_session.set_push_to_talk_pressed(False)
        self._set_status(self._voice_text("voice_running"))

    def _voice_text(self, key: str, *, lang: str | None = None) -> str:
        language = lang or self.voice_ui_language_var.get()
        texts = {
            "zh": {
                "settings_title": "语音设置",
                "ui_language": "界面语言",
                "voice_reply_language": "语音回复语言",
                "voice_speaker": "Voice Speaker",
                "input_mode": "Input Mode",
                "input_mode_keep": "持续监听",
                "input_mode_ptt": "按住说话",
                "end_smooth": "EndSmooth(ms)",
                "vad_silence": "VAD Silence(ms)",
                "custom_vad": "Custom VAD",
                "apply": "应用",
                "close": "关闭",
                "voice_start": "Voice Start",
                "voice_stop": "Voice Stop",
                "push_to_talk_hint": "按住 F12 说话（全局热键）",
                "menu_settings": "设置",
                "ptt_key": "按住说话按键",
                "voice_engine": "语音引擎",
                "ready_message": "Co-Pilot 已就绪。语音模式下按住 {key} 说话。",
                "voice_disabled": "语音已被 VOICE_ENABLED=false 禁用",
                "voice_running": "Voice running",
                "voice_stopped": "Voice stopped",
                "voice_settings_applied": "语音设置已应用",
                "voice_start_failed": "语音启动失败：{error}",
                "voice_apply_failed": "应用语音设置失败：{error}",
                "voice_backend_processing": "正在通过后台 agent 处理语音指令...",
                "processing": "处理中...",
                "tts_queued": "TTS Playback: 最新回复已提交播报",
                "tts_unavailable": "TTS Playback 不可用；后台结果已显示在 UI",
            },
            "en": {
                "settings_title": "Voice Settings",
                "ui_language": "UI Language",
                "voice_reply_language": "Voice Reply Language",
                "voice_speaker": "Voice Speaker",
                "input_mode": "Input Mode",
                "input_mode_keep": "Continuous Listen",
                "input_mode_ptt": "Push to Talk",
                "end_smooth": "EndSmooth(ms)",
                "vad_silence": "VAD Silence(ms)",
                "custom_vad": "Custom VAD",
                "apply": "Apply",
                "close": "Close",
                "voice_start": "Voice Start",
                "voice_stop": "Voice Stop",
                "push_to_talk_hint": "Hold F12 to speak (global)",
                "menu_settings": "Settings",
                "ptt_key": "Push-to-talk Key",
                "voice_engine": "Voice Engine",
                "ready_message": "Co-Pilot is ready. Hold {key} to speak in voice mode.",
                "voice_disabled": "Voice is disabled by VOICE_ENABLED=false",
                "voice_running": "Voice running",
                "voice_stopped": "Voice stopped",
                "voice_settings_applied": "Voice settings applied",
                "voice_start_failed": "Voice start failed: {error}",
                "voice_apply_failed": "Apply voice settings failed: {error}",
                "voice_backend_processing": "Processing voice command via backend agent...",
                "processing": "Processing...",
                "tts_queued": "TTS Playback: latest reply submitted",
                "tts_unavailable": "TTS Playback unavailable; backend result shown in UI",
            },
        }
        return texts.get(language, texts["zh"]).get(key, key)

    def _current_ui_lang(self) -> str:
        lang = (self.voice_ui_language_var.get() or "zh").strip().lower()
        return "en" if lang == "en" else "zh"

    def _current_voice_lang(self) -> str:
        lang = (self.voice_reply_language_var.get() or "auto").strip().lower()
        if lang in {"zh", "en"}:
            return lang
        return self._current_ui_lang()

    def _refresh_voice_hint_text(self) -> None:
        key = self.voice_ptt_key_var.get().strip().upper() or "F12"
        if (self.voice_ui_language_var.get() or "zh").strip().lower() == "en":
            self.voice_ptt_hint_var.set(f"Hold {key} to speak (global)")
        else:
            self.voice_ptt_hint_var.set(f"按住 {key} 说话（全局热键）")

    def _init_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Root.TFrame", background="#EEF3FA")
        style.configure("Card.TFrame", background="#FFFFFF", relief="flat")
        style.configure("HeaderTitle.TLabel", background="#EEF3FA", foreground="#0B1220", font=("Segoe UI Semibold", 22))
        style.configure("HeaderMeta.TLabel", background="#EEF3FA", foreground="#5E6C84", font=("Segoe UI", 10))
        style.configure("Status.TLabel", background="#DCE7F5", foreground="#1A2433", font=("Segoe UI Semibold", 10), padding=(10, 4))
        style.configure("Primary.TButton", font=("Segoe UI Semibold", 11), padding=(16, 10))
        style.map("Primary.TButton", background=[("active", "#1E40AF"), ("!disabled", "#1D4ED8")], foreground=[("!disabled", "#FFFFFF")])
        style.configure("InputHint.TLabel", background="#FFFFFF", foreground="#5E6C84", font=("Segoe UI", 9))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, style="Root.TFrame", padding=(20, 18, 20, 16))
        outer.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(outer, style="Root.TFrame")
        header.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(header, text="External Agent Chat", style="HeaderTitle.TLabel").pack(side=tk.LEFT)
        ttk.Label(header, text=f"Model: {self.model} | UDP: {self.plugin_host}:{self.plugin_port}", style="HeaderMeta.TLabel").pack(side=tk.RIGHT, pady=(10, 0))

        health_card = ttk.Frame(outer, style="Card.TFrame", padding=(14, 10, 14, 10))
        health_card.pack(fill=tk.X, pady=(0, 10))
        self._create_health_item(health_card, "xpc", "XPC")
        self._create_health_item(health_card, "plugin", "Plugin")
        self._create_health_item(health_card, "llm", "LLM")
        self._create_health_item(health_card, "voice_gateway", "Voice Gateway")
        self._create_health_item(health_card, "backend", "Backend Running")
        self._create_health_item(health_card, "tts", "TTS Playback")

        workflow_bar = ttk.Frame(outer, style="Card.TFrame", padding=(14, 8, 14, 8))
        workflow_bar.pack(fill=tk.X, pady=(0, 10))
        self.workflow_stage_var = tk.StringVar(master=self.root, value="SOP Stage: unavailable")
        self.workflow_step_var = tk.StringVar(master=self.root, value="Current Step: unavailable")
        self.workflow_next_var = tk.StringVar(master=self.root, value="Next: unavailable")
        ttk.Label(workflow_bar, textvariable=self.workflow_stage_var, style="Status.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(workflow_bar, textvariable=self.workflow_step_var, style="Status.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(workflow_bar, textvariable=self.workflow_next_var, style="Status.TLabel").pack(side=tk.LEFT)

        chat_card = ttk.Frame(outer, style="Card.TFrame", padding=(10, 10, 10, 10))
        chat_card.pack(fill=tk.BOTH, expand=True)

        self.chat_canvas = tk.Canvas(chat_card, bg="#F8FBFF", bd=0, highlightthickness=0)
        chat_scroll = ttk.Scrollbar(chat_card, orient=tk.VERTICAL, command=self.chat_canvas.yview)
        self.chat_canvas.configure(yscrollcommand=chat_scroll.set)
        self.chat_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.messages_frame = tk.Frame(self.chat_canvas, bg="#F8FBFF")
        self.chat_window_id = self.chat_canvas.create_window((0, 0), window=self.messages_frame, anchor="nw")
        self.messages_frame.bind("<Configure>", self._on_messages_configure)
        self.chat_canvas.bind("<Configure>", self._on_canvas_resize)

        composer_card = ttk.Frame(outer, style="Card.TFrame", padding=(12, 12, 12, 10))
        composer_card.pack(fill=tk.X, pady=(10, 0))

        control_row = ttk.Frame(composer_card, style="Card.TFrame")
        control_row.pack(fill=tk.X)

        self.voice_button = ttk.Button(control_row, text=self._voice_text("voice_start"), style="Primary.TButton", command=self._toggle_voice_session)
        self.voice_button.pack(side=tk.LEFT)
        ttk.Button(control_row, text=self._voice_text("settings_title"), command=self._open_voice_settings).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(control_row, textvariable=self.voice_ptt_hint_var, style="InputHint.TLabel").pack(side=tk.LEFT, padx=(16, 0))

        bottom_row = ttk.Frame(composer_card, style="Card.TFrame")
        bottom_row.pack(fill=tk.X, pady=(8, 0))
        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(bottom_row, textvariable=self.status_var, style="Status.TLabel")
        self.status_label.pack(side=tk.RIGHT)

    def _open_voice_settings(self) -> None:
        if self._voice_settings_window is not None and self._voice_settings_window.winfo_exists():
            self._voice_settings_window.lift()
            self._voice_settings_window.focus_force()
            return
        win = tk.Toplevel(self.root)
        win.title(self._voice_text("settings_title"))
        win.geometry("720x430")
        win.transient(self.root)
        win.grab_set()
        self._voice_settings_window = win

        body = ttk.Frame(win, padding=18)
        body.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(body, text=self._voice_text("voice_engine"), style="HeaderTitle.TLabel")
        title.pack(anchor="w", pady=(0, 12))

        lang_row = ttk.Frame(body)
        lang_row.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(lang_row, text=self._voice_text("ui_language")).pack(side=tk.LEFT)
        ui_lang = ttk.Combobox(lang_row, width=12, state="readonly", textvariable=self.voice_ui_language_var, values=("zh", "en", "auto"))
        ui_lang.pack(side=tk.LEFT, padx=(8, 16))
        ttk.Label(lang_row, text=self._voice_text("voice_reply_language")).pack(side=tk.LEFT)
        reply_lang = ttk.Combobox(lang_row, width=12, state="readonly", textvariable=self.voice_reply_language_var, values=("auto", "zh", "en"))
        reply_lang.pack(side=tk.LEFT, padx=(8, 0))

        mode_row = ttk.Frame(body)
        mode_row.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(mode_row, text=self._voice_text("input_mode")).pack(side=tk.LEFT)
        input_mode = ttk.Combobox(
            mode_row,
            width=16,
            state="readonly",
            textvariable=self.voice_input_mod_var,
            values=("keep_alive", "push_to_talk"),
        )
        input_mode.pack(side=tk.LEFT, padx=(8, 16))
        ttk.Label(mode_row, text=self._voice_text("ptt_key")).pack(side=tk.LEFT)
        ptt_key = ttk.Combobox(mode_row, width=10, state="readonly", textvariable=self.voice_ptt_key_var, values=("f8", "f9", "f10", "f11", "f12", "pause"))
        ptt_key.pack(side=tk.LEFT, padx=(8, 0))

        speaker_row = ttk.Frame(body)
        speaker_row.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(speaker_row, text=self._voice_text("voice_speaker")).pack(side=tk.LEFT)
        speaker = ttk.Combobox(
            speaker_row,
            width=34,
            state="readonly",
            textvariable=self.voice_speaker_var,
            values=(
                "zh_female_vv_jupiter_bigtts",
                "zh_female_xiaohe_jupiter_bigtts",
                "zh_male_yunzhou_jupiter_bigtts",
                "zh_male_xiaotian_jupiter_bigtts",
            ),
        )
        speaker.pack(side=tk.LEFT, padx=(8, 0))

        vad_row = ttk.Frame(body)
        vad_row.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(vad_row, text=self._voice_text("end_smooth")).pack(side=tk.LEFT)
        tk.Entry(vad_row, width=8, textvariable=self.voice_end_smooth_var).pack(side=tk.LEFT, padx=(8, 16))
        ttk.Label(vad_row, text=self._voice_text("vad_silence")).pack(side=tk.LEFT)
        tk.Entry(vad_row, width=8, textvariable=self.voice_vad_silence_var).pack(side=tk.LEFT, padx=(8, 16))
        ttk.Checkbutton(vad_row, text=self._voice_text("custom_vad"), variable=self.voice_custom_vad_var).pack(side=tk.LEFT)

        button_row = ttk.Frame(body)
        button_row.pack(fill=tk.X, pady=(16, 0))
        ttk.Button(button_row, text=self._voice_text("apply"), command=self._apply_voice_runtime_settings_from_ui).pack(side=tk.LEFT)
        ttk.Button(button_row, text=self._voice_text("close"), command=win.destroy).pack(side=tk.RIGHT)
        win.protocol("WM_DELETE_WINDOW", win.destroy)

    def _apply_voice_runtime_settings_from_ui(self) -> None:
        self._apply_voice_runtime_settings()
        if self._voice_settings_window is not None and self._voice_settings_window.winfo_exists():
            self._voice_settings_window.destroy()
            self._voice_settings_window = None
            self.root.after(0, self._open_voice_settings)

    def _create_health_item(self, parent: ttk.Frame, key: str, title: str) -> None:
        row = tk.Frame(parent, bg="#FFFFFF")
        row.pack(side=tk.LEFT, padx=(0, 24))
        dot = tk.Label(row, text="●", fg="#94A3B8", bg="#FFFFFF", font=("Segoe UI Symbol", 11))
        dot.pack(side=tk.LEFT)
        label = tk.Label(row, text=f"{title}: Unknown", fg="#334155", bg="#FFFFFF", font=("Segoe UI", 10))
        label.pack(side=tk.LEFT, padx=(6, 0))
        self.health_widgets[key] = {"dot": dot, "label": label}

    def _set_health_item(self, key: str, *, level: str, text: str) -> None:
        item = self.health_widgets.get(key)
        if item is None:
            return
        colors = {"ok": "#16A34A", "busy": "#2563EB", "warn": "#F59E0B", "err": "#DC2626"}
        item["dot"].configure(fg=colors.get(level, "#94A3B8"))
        item["label"].configure(text=text)

    def _on_messages_configure(self, event=None) -> None:
        self.chat_canvas.configure(scrollregion=self.chat_canvas.bbox("all"))

    def _on_canvas_resize(self, event) -> None:
        width = max(200, event.width)
        self.chat_canvas.itemconfigure(self.chat_window_id, width=width)
        wrap = max(340, int(width * 0.62))
        for bubble in self.bubble_labels:
            bubble.configure(wraplength=wrap)

    @staticmethod
    def _init_openai_client():
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing.")
        from openai import OpenAI

        base_url = os.getenv("OPENAI_BASE_URL")
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "max_retries": max(0, min(int(os.getenv("OPENAI_MAX_RETRIES", "0")), 2)),
        }
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    def _model_request_overrides(self) -> dict[str, Any]:
        """Apply provider-specific latency controls only when using DeepSeek."""
        model = str(getattr(self, "model", "") or "").lower()
        base_url = (os.getenv("OPENAI_BASE_URL") or "").lower()
        if "deepseek" not in model and "api.deepseek.com" not in base_url:
            return {}
        mode = getattr(self, "_deepseek_thinking_mode", "disabled")
        return {"extra_body": {"thinking": {"type": mode}}}

    def _append_chat(self, role: str, text: str) -> None:
        role_key = role.strip().lower()
        _log_dialogue(role, text)
        outer = tk.Frame(self.messages_frame, bg="#F8FBFF")
        outer.pack(fill=tk.X, pady=6, padx=8)

        if role_key.startswith("pilot"):
            anchor = "e"
            role_fg = "#1E40AF"
            bubble_bg = "#1D4ED8"
            bubble_fg = "#FFFFFF"
            justify = tk.RIGHT
        elif role_key == "backend":
            anchor = "w"
            role_fg = "#0F766E"
            bubble_bg = "#ECFEFF"
            bubble_fg = "#0F172A"
            justify = tk.LEFT
        elif role_key == "voice":
            anchor = "w"
            role_fg = "#7C3AED"
            bubble_bg = "#F5F3FF"
            bubble_fg = "#1E1B4B"
            justify = tk.LEFT
        elif role_key == "agent":
            anchor = "w"
            role_fg = "#0F766E"
            bubble_bg = "#ECFEFF"
            bubble_fg = "#0F172A"
            justify = tk.LEFT
        else:
            anchor = "w"
            role_fg = "#64748B"
            bubble_bg = "#E2E8F0"
            bubble_fg = "#0F172A"
            justify = tk.LEFT

        ts = time.strftime("%H:%M:%S")
        role_label = tk.Label(outer, text=f"{role}  {ts}", fg=role_fg, bg="#F8FBFF", font=("Segoe UI Semibold", 9))
        role_label.pack(anchor=anchor, padx=4, pady=(0, 2))

        bubble = tk.Label(
            outer,
            text=text,
            fg=bubble_fg,
            bg=bubble_bg,
            justify=justify,
            anchor="w",
            padx=12,
            pady=10,
            font=("Segoe UI", 11),
            wraplength=max(340, int(self.chat_canvas.winfo_width() * 0.62)),
        )
        bubble.pack(anchor=anchor, padx=4)
        self.bubble_labels.append(bubble)
        self.chat_canvas.update_idletasks()
        self.chat_canvas.yview_moveto(1.0)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _toggle_voice_session(self) -> None:
        if not self.voice_config.enabled:
            self._set_status(self._voice_text("voice_disabled"))
            return
        try:
            if self.voice_ui_running and self.voice_session is not None:
                self.voice_session.stop()
                self.voice_ui_running = False
                self.voice_button.configure(text=self._voice_text("voice_start"))
                self._set_status(self._voice_text("voice_stopped"))
                return
            if self.voice_session is None:
                self.voice_session = select_and_start_voice_session(self.voice_config, self.voice, log_fn=self._log_terminal)
            else:
                self.voice_session.start()
            self.voice_ui_running = True
            self.voice_button.configure(text=self._voice_text("voice_stop"))
            self._set_status(self._voice_text("voice_running"))
        except Exception as exc:
            self._set_status(self._voice_text("voice_start_failed").format(error=type(exc).__name__))
            self._log_terminal(f"[voice] toggle failed: {type(exc).__name__}: {exc}")

    def _apply_voice_runtime_settings(self) -> None:
        self._sync_voice_env_from_vars()
        try:
            self.voice_config = VoiceConfig.from_env()
            if self.voice_session is not None and self.voice_ui_running:
                self.voice_session.stop()
                self.voice_session = select_and_start_voice_session(self.voice_config, self.voice, log_fn=self._log_terminal)
            self._apply_voice_session_runtime_flags()
            self._refresh_voice_hint_text()
            if self._hotkey_listener is None:
                self._bind_tk_push_to_talk_fallback()
            self._set_status(self._voice_text("voice_settings_applied"))
            self._log_terminal(
                "[voice_settings] "
                + json.dumps(
                    {
                        "speaker": os.environ.get("VOLCENGINE_TTS_SPEAKER"),
                        "input_mod": os.environ.get("DOUBAO_INPUT_MOD"),
                        "end_smooth_ms": os.environ.get("DOUBAO_END_SMOOTH_MS"),
                        "custom_vad": os.environ.get("DOUBAO_ENABLE_CUSTOM_VAD"),
                        "vad_silence_ms": os.environ.get("VOICE_VAD_SILENCE_MS"),
                        "ptt_key": os.environ.get("VOICE_PTT_KEY"),
                    },
                    ensure_ascii=False,
                )
            )
        except Exception as exc:
            self._set_status(self._voice_text("voice_apply_failed").format(error=type(exc).__name__))
            self._log_terminal(f"[voice_settings] apply failed: {type(exc).__name__}: {exc}")

    def _sync_voice_env_from_vars(self) -> None:
        os.environ["VOLCENGINE_TTS_SPEAKER"] = self.voice_speaker_var.get().strip()
        os.environ["DOUBAO_INPUT_MOD"] = self.voice_input_mod_var.get().strip()
        os.environ["DOUBAO_END_SMOOTH_MS"] = self.voice_end_smooth_var.get().strip()
        os.environ["DOUBAO_ENABLE_CUSTOM_VAD"] = "true" if self.voice_custom_vad_var.get() else "false"
        os.environ["VOICE_VAD_SILENCE_MS"] = self.voice_vad_silence_var.get().strip()
        os.environ["VOICE_UI_LANGUAGE"] = self.voice_ui_language_var.get().strip()
        os.environ["VOICE_REPLY_LANGUAGE"] = self.voice_reply_language_var.get().strip()
        os.environ["VOICE_PTT_KEY"] = self.voice_ptt_key_var.get().strip()
        os.environ["DOUBAO_BOT_NAME"] = "副驾语音网关"
        system_role_map = {
            "zh": (
                "你是前台实时语音交互代理。你的职责仅限语音接入、简短确认和澄清。"
                "凡涉及新事实、飞行状态、控制指令、执行结果，必须等待后台分析Agent确认后再回复。"
                "在未确认前只允许回复笼统过渡语，不得编造参数、状态或执行结果。"
            ),
            "en": (
                "You are the front-end realtime voice gateway. Your job is limited to listening, brief acknowledgment, and clarification. "
                "Any new fact, flight state, control instruction, or execution result must wait for backend agent confirmation. "
                "Before confirmation, only give short transition phrases and never invent parameters, state, or results."
            ),
        }
        os.environ["DOUBAO_SYSTEM_ROLE"] = system_role_map.get(self.voice_ui_language_var.get().strip(), system_role_map["zh"])
        speech_style_map = {
            "zh": "语气简洁、专业、克制。优先使用短句确认，不扩展推断。",
            "en": "Concise, professional, and restrained. Prefer short confirmations and avoid speculation.",
        }
        os.environ["DOUBAO_SPEAKING_STYLE"] = speech_style_map.get(self.voice_ui_language_var.get().strip(), speech_style_map["zh"])

    def _apply_voice_session_runtime_flags(self) -> None:
        if self.voice_session is None:
            return
        try:
            self.voice_session.set_push_to_talk(self._is_push_to_talk_mode())
            self.voice_session.set_voice_reply_language(self.voice_reply_language_var.get().strip())
            self.voice_session.set_ptt_key(self.voice_ptt_key_var.get().strip())
        except Exception as exc:
            self._log_terminal(f"[voice_settings] runtime flag apply failed: {type(exc).__name__}: {exc}")

    def _is_push_to_talk_mode(self) -> bool:
        return self.voice_input_mod_var.get().strip().lower() == "push_to_talk"

    @staticmethod
    def _log_terminal(message: str) -> None:
        print(message, flush=True)

    def _on_background_tool_complete(self, job: BackgroundToolJob) -> None:
        payload = {
            "job_id": job.job_id,
            "tool": job.tool_name,
            "status": job.status,
            "result": job.result,
            "error": job.error,
            "created_at": job.created_at,
            "finished_at": job.finished_at,
        }
        self._log_terminal("[bg_tool_done] " + json.dumps(payload, ensure_ascii=False))
        summary = self._format_bg_job_summary(job, lang=self._current_voice_lang())
        with self._bg_summary_lock:
            self._pending_bg_summaries.append(summary)

    @staticmethod
    def _format_bg_job_summary(job: BackgroundToolJob, *, lang: str = "zh") -> str:
        if job.result is None:
            if lang == "en":
                return f"{job.tool_name} background task finished without a result."
            return f"{job.tool_name} 后台任务结束，但未返回结果。"
        ok = bool(job.result.get("ok"))
        if job.tool_name == "set_target_pitch_deg":
            target = ExternalAgentChatApp._format_spoken_number(job.result.get("target_pitch_deg"), decimals=1)
            final = ExternalAgentChatApp._format_spoken_number(job.result.get("final_pitch_deg"), decimals=1)
            if lang == "en":
                if ok:
                    return f"Backend complete: pitch target {target} degrees reached, current pitch about {final} degrees."
                return f"Backend finished: pitch target {target} degrees did not converge in time, current pitch about {final} degrees."
            if ok:
                return f"后台执行完成：俯仰目标 {target}° 已达到，当前约 {final}°。"
            return f"后台执行结束：俯仰目标 {target}° 未在时限内收敛，当前约 {final}°。"
        if job.tool_name == "turn_to_heading":
            target = ExternalAgentChatApp._format_spoken_number(job.result.get("target_heading_deg"), decimals=0)
            final = ExternalAgentChatApp._format_spoken_number(job.result.get("final_heading_deg"), decimals=0)
            if lang == "en":
                if ok:
                    return f"Backend complete: heading target {target} degrees reached, current heading about {final} degrees."
                return f"Backend finished: heading target {target} degrees did not converge in time, current heading about {final} degrees."
            if ok:
                return f"后台执行完成：航向目标 {target}° 已达到，当前约 {final}°。"
            return f"后台执行结束：航向目标 {target}° 未在时限内收敛，当前约 {final}°。"
        if ok:
            if lang == "en":
                return f"Backend complete: {job.tool_name} succeeded."
            return f"后台执行完成：{job.tool_name} 成功。"
        if lang == "en":
            return f"Backend finished: {job.tool_name} failed ({job.result.get('error', 'unknown_error')})."
        return f"后台执行结束：{job.tool_name} 失败（{job.result.get('error', 'unknown_error')}）。"

    def _drain_bg_summaries(self) -> list[str]:
        with self._bg_summary_lock:
            if not self._pending_bg_summaries:
                return []
            out = self._pending_bg_summaries[:]
            self._pending_bg_summaries.clear()
            return out

    def _apply_initial_response(self, key, event):
        library = self.initial_response_library
        metadata = library.metadata(key)
        context = event["context"]
        started = time.monotonic()
        if metadata["kind"] == "control":
            result = self.tools.control_runtime.apply_initial_response(library, key, context)
        else:
            observed = (context.get("latest") or {}).get("timestamp_s")
            maximum_age = self.tools.control_runtime.max_state_age_s
            result = ({"ok": True, "disposition": "notify_only"} if isinstance(observed, (int, float))
                      and 0 <= time.time() - observed <= maximum_age else
                      {"ok": False, "error": "stale_initial_observation"})
        record = {"policy_id": key, "version": metadata["version"], "kind": metadata["kind"],
                  "validation_status": metadata["validation_status"], "effect": metadata["effect"],
                  "exit": metadata["exit"], "ok": result.get("ok", False),
                  "deduped": result.get("deduped", False), "error": result.get("error"),
                  "detail": result.get("detail"), "disposition": result.get("disposition"),
                  "plan_id": result.get("plan_id"), "mode": result.get("mode"),
                  "observation_timestamp_s": (context.get("latest") or {}).get("timestamp_s"),
                  "timestamp_s": time.time(), "submission_ms": round((time.monotonic() - started) * 1000, 1)}
        self._log_terminal("[initial_response_result] " + json.dumps(record, ensure_ascii=False))
        if record["ok"] and not record["deduped"]:
            language = "en" if self._current_voice_lang() == "en" else "zh"
            text = metadata["notice"][language]
            self.root.after(0, lambda: self._show_initial_response(text, started))
        return record

    def _show_initial_response(self, text, started):
        self._deliver_proactive_speech(text, text, started, source="initial_response")

    def _deliver_proactive_speech(self, text, overlay, started, *, source, voice_text=None,
                                 topic=None, change="new", urgency="caution"):
        """Single UI-thread output for unsolicited messages; never changes control authority."""
        if source == "speak_to_user":
            if not self.communication.accept(topic, change, text,
                    supervision_revision=self.supervision.snapshot()["revision"],
                    cooldown_s=self.proactive_watchdog.cooldown_s, urgency=urgency):
                self._log_terminal("[proactive_suppressed] " + json.dumps({
                    "reason": "topic_already_communicated", "topic": topic, "change": change,
                    "urgency": urgency}, ensure_ascii=False))
                return False
        else:
            self.communication.record_reply(text, source=source)
        self.state.append("assistant", text)
        self._last_proactive_reply = text
        self._append_chat("Agent", text)
        self._send_overlay_to_plugin(overlay)
        self._set_status(("Co-pilot: " if self._current_voice_lang() == "en" else "副驾驶：") + overlay)
        self._log_terminal("[proactive_speech] " + json.dumps({
            "source": source, "reply": text, "topic": topic, "change": change, "urgency": urgency,
            "timestamp_s": time.time()}, ensure_ascii=False))
        if source == "initial_response":
            self._log_terminal("[initial_response_notice] " + text)
        ExternalAgentChatApp._speak_proactive_result(self, voice_text or text, started)
        return True

    def _current_speech_event(self, event):
        trigger = (event.semantic_context or {}).get("context") or {}
        revision = (trigger.get("supervision") or {}).get("revision", 0)
        return revision == self.supervision.snapshot()["revision"]

    def _enqueue_semantic_attention(self, payload: dict[str, Any]) -> bool:
        return self._enqueue_proactive_event(ProactiveEvent(
            event_type="semantic_attention", severity="review", phase="", risks=[], key_metrics={},
            confidence=payload["decision"].get("confidence") or 0.0, semantic_context=payload,
        ))

    def _enqueue_proactive_event(self, event: ProactiveEvent) -> bool:
        try:
            self.proactive_events.put_nowait(event)
            self._log_terminal(
                "[proactive_event] "
                + json.dumps(
                    {
                        "event_type": event.event_type,
                        "severity": event.severity,
                        "phase": event.phase,
                        "confidence": event.confidence,
                        "key_metrics": event.key_metrics,
                    },
                    ensure_ascii=False,
                )
            )
            return True
        except queue.Full:
            self._log_terminal("[proactive_event] dropped because queue is full")
            return False

    def _on_control_sequence_event(self, event: ControlSequenceRuntimeEvent) -> None:
        backend = ExternalAgentChatApp._control_backend_name(self)
        self._log_terminal(
            "[control_runtime_event] "
            + json.dumps({"backend": backend, **event.to_dict()}, ensure_ascii=False)
        )
        if backend == "reactive_policy":
            return
        should_replan = event.status == "replan_required"
        if not should_replan:
            return
        try:
            self.control_replan_events.put_nowait(event)
            # The UI's existing poll drains this queue. Calling Tk here waits for
            # the UI while the runtime holds its lock; the UI also reads that lock.
        except queue.Full:
            self._log_terminal("[control_sequence_event] replan queue full; event dropped")

    def _schedule_control_replan(self) -> None:
        if ExternalAgentChatApp._control_backend_name(self) == "reactive_policy":
            return
        if self.fast_inflight or self.llm_inflight or self.proactive_inflight or self._control_replan_inflight:
            return
        try:
            event = self.control_replan_events.get_nowait()
        except queue.Empty:
            return
        authorization = self.tools.control_runtime.current_task()
        if authorization is None:
            self.control_replan_events.task_done()
            return
        control_status = self.tools.control_status()
        active_plan = control_status.get("active_plan") or {}
        if event.task_id != authorization.task_id or event.plan_id != active_plan.get("plan_id"):
            self.control_replan_events.task_done()
            self._log_terminal(
                "[control_replan_discarded] "
                + json.dumps(
                    {
                        "reason": "obsolete_event",
                        "event_task_id": event.task_id,
                        "current_task_id": authorization.task_id,
                        "event_plan_id": event.plan_id,
                        "active_plan_id": active_plan.get("plan_id"),
                    },
                    ensure_ascii=False,
                )
            )
            return
        key = (authorization.task_id, str(event.plan_id or ""), event.reason)
        if key in self._control_replan_seen:
            self.control_replan_events.task_done()
            return
        self._control_replan_seen.add(key)
        self.control_replan_events.task_done()
        with self._control_replan_lock:
            self._control_replan_inflight = True
        threading.Thread(
            target=self._run_hidden_control_replan,
            args=(event, authorization.generation),
            daemon=True,
            name="control_artifact_replan",
        ).start()

    def _control_backend_name(self) -> str:
        tools = getattr(self, "tools", None)
        backend = getattr(tools, "control_backend", None)
        value = getattr(backend, "value", backend)
        if value in {"sequence", "timed_code", "reactive_policy", "jev_control"}:
            return str(value)
        tool_name = getattr(tools, "control_tool_name", "execute_control_sequence_plan")
        return {
            "execute_timed_control_program": "timed_code",
            "execute_flight_policy": "reactive_policy",
            "execute_jev_goal": "jev_control",
        }.get(str(tool_name), "sequence")

    def _control_tool_name(self) -> str:
        tools = getattr(self, "tools", None)
        name = getattr(tools, "control_tool_name", None)
        if isinstance(name, str) and name:
            return name
        return {
            "sequence": "execute_control_sequence_plan",
            "timed_code": "execute_timed_control_program",
            "reactive_policy": "execute_flight_policy",
            "jev_control": "execute_jev_goal",
        }[ExternalAgentChatApp._control_backend_name(self)]

    def _tool_schemas_for_backend(self) -> list[dict[str, Any]]:
        tools = getattr(self, "tools", None)
        backend = getattr(tools, "control_backend", None)
        if backend is None:
            backend = ExternalAgentChatApp._control_backend_name(self)
        profile = getattr(tools, "aircraft_profile", None)
        tuning = getattr(profile, "reactive_policy", None)
        return AgentToolBridge.tool_schemas(
            control_backend=backend,
            reactive_tuning=tuning,
        )

    def _submit_control_artifact(self, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        submit = getattr(self.tools, "submit_control_artifact", None)
        if callable(submit):
            return submit(arguments, **kwargs)
        # Compatibility for unit-test doubles and older bridge instances.
        return self.tools.submit_control_sequence(arguments, **kwargs)

    def _control_planner_prompt(self, *, hidden: bool) -> str:
        backend = ExternalAgentChatApp._control_backend_name(self)
        tool_name = ExternalAgentChatApp._control_tool_name(self)
        profile = getattr(self, "aircraft_profile", AircraftProfile())
        if backend == "jev_control":
            if getattr(getattr(self.tools, "control_runtime", None), "low_level", "direct") == "autopilot":
                from agent_core.flight_skills import SKILL_PLANNER_PROMPT, skills_enabled
                if skills_enabled():
                    return SKILL_PLANNER_PROMPT
                from agent_core.jev_autopilot_runtime import AUTOPILOT_PLANNER_PROMPT
                return GOAL_PLANNER_PROMPT + AUTOPILOT_PLANNER_PROMPT
            return GOAL_PLANNER_PROMPT
        prefix = (
            f"Return exactly one {tool_name} tool call immediately. "
            "Do not output analysis, reasoning, explanation, acknowledgement, or prose. "
            "Use state_context.navigation for navigation instruments; when a signal-valid field "
            "is false or null, treat its deviation or distance as unavailable, never as captured. "
        )
        if backend == "reactive_policy":
            return (
                "You are the feedback-policy planner for an X-Plane co-pilot. "
                + prefix
                + f"The active aircraft profile is {profile.profile_id} and its reactive tuning is "
                f"{profile.reactive_policy.tuning_id}. "
                + "Build a bounded 10 Hz policy whose stages read live aircraft state locally. "
                "The pilot's latest instruction and measured state override any inferred phase or stale SOP workflow label; "
                "never refuse an authorized control update because the phase label appears inconsistent. "
                "Treat the active profile in the request and the tool schema as authoritative. Explicit pilot targets "
                "take precedence when they are within that profile; otherwise use its nominal values. Never transfer "
                "targets, gains, deadbands, output envelopes, or slew rates from another aircraft profile. "
                "Use schema_version 2. Define one root baseline as an eight-value vector in pitch, roll, rudder, "
                "throttle, speedbrake, flaps, gear, parkbrake order. Use one stage when possible; each stage's "
                "controls object contains only the constant or feedback overrides necessary for that stage, and exactly "
                "one of duration_ticks or until; an until stage must include timeout_ticks. Use feedback laws "
                "for state targets and stable_ticks to reject one-frame crossings. An omitted feedback bias "
                "uses that channel's baseline value. on_complete is the same "
                "eight-value vector; omit on_timeout when it is identical. These terminal controls must arrest "
                "the previous trend. Feedback output is bias + kp * "
                "(target - observed) plus optional integral and derivative terms. Axis outputs are sustained raw "
                "control inputs, not target angles: positive logical pitch is nose-up, positive roll is right-wing-down. "
                "Express maneuver objectives as state setpoints and use only feedback pairs allowed by the active "
                "profile. Use measured controls as biases where appropriate, coordinate longitudinal, lateral, "
                "directional, power, and configuration channels, and keep roll controlled during nominal straight flight. "
                "For level-off, command a suitable attitude or vertical-state target instead of sustained forward stick. "
                "In an until stage, every primary axis must use feedback or a neutral zero constant; never hold a "
                "nonzero constant stick input while waiting for a state target. "
                "Preserve the latest gear, flaps, speedbrake, and parking-brake "
                "configuration unless the pilot explicitly asks to change it. Choose timeout_ticks from the target "
                "distance and current trend rather than using a short fixed timeout. Omit optional feedback fields "
                "when their defaults are sufficient. Do not emit the legacy expanded per-channel constant-law "
                "object; coordinate all eight channels through the root baseline plus sparse stage overrides."
            )
        if backend == "timed_code":
            return (
                "You are the timed-program planner for an X-Plane co-pilot. "
                + prefix
                + "Use hold_for and ramp_for statements with complete eight-channel control objects. "
                "Generate 50 ticks at 10 Hz for continuing control, or a terminal 10-50 tick program. "
                "This program is open loop, so use the latest state and trend to coordinate every channel. "
                + CONTROL_SEQUENCE_SEMANTICS_PROMPT
            )
        role = "hidden rolling" if hidden else "real-time"
        return (
            f"You are the {role} control planner for an X-Plane co-pilot. "
            + prefix
            + "Use hold and ramp segments whenever possible; use samples only when necessary. "
            "Generate the next 50 ticks at 10 Hz. For a continuing target, set continue_after=true; "
            "when the target is achieved, return a terminal 10-50 tick plan with continue_after=false. "
            "The fixed integer vector order is pitch, roll, rudder, throttle, speedbrake, flaps, gear, parkbrake. "
            "Exact ranges are pitch/roll/rudder/throttle [-100,100], speedbrake [-50,150], "
            "flaps [0,100], and gear/parkbrake {0,1}. Coordinate all channels. "
            + CONTROL_SEQUENCE_SEMANTICS_PROMPT
        )

    def _domain_knowledge_messages(self, purpose: str) -> list[dict[str, str]]:
        pack = getattr(self, "domain_knowledge", None)
        profile_id = getattr(getattr(self, "aircraft_profile", None), "profile_id", None)
        messages = reference_messages(pack, profile_id)
        if messages:
            self._log_terminal("[domain_knowledge] " + json.dumps({
                "purpose": purpose, "pack_id": pack["pack_id"], "profile_id": profile_id,
                "topic_ids": [topic["id"] for topic in pack["topics"]],
                "status": "provided_to_llm"}, ensure_ascii=False))
        return messages

    def _request_control_sequence(
        self,
        *,
        system: str,
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        tool_name = ExternalAgentChatApp._control_tool_name(self)
        control_tools = [
            item for item in ExternalAgentChatApp._tool_schemas_for_backend(self)
            if item["function"]["name"] == tool_name
        ]
        if len(control_tools) != 1:
            raise RuntimeError(f"control tool schema unavailable: {tool_name}")
        knowledge = ExternalAgentChatApp._domain_knowledge_messages(self, "control_planner")
        first_budget = getattr(
            self,
            "_control_planner_max_tokens",
            DEFAULT_CONTROL_PLANNER_MAX_TOKENS,
        )
        retry_enabled = getattr(self, "_control_planner_retry_on_truncation", True)
        is_jev = ExternalAgentChatApp._control_backend_name(self) == "jev_control"
        from agent_core.flight_skills import skills_enabled
        is_skill = is_jev and skills_enabled()
        if is_skill:
            from agent_core.flight_skills import skill_tool_schema
            control_tools = [skill_tool_schema(allow_keep=bool(payload.get("internal_review")),
                                               allow_defer=not payload.get("internal_review"))]
        attempts = 2 if retry_enabled or is_jev else 1
        started = time.monotonic()
        deadline = started + timeout_s
        repair = None
        for attempt in range(attempts):
            remaining_s = min(timeout_s, deadline - time.monotonic())
            if remaining_s < 0.75:
                raise RuntimeError(
                    "control planner retry deadline exhausted"
                )
            retry_note = ""
            if repair is not None:
                retry_note = (
                    " The previous strategy failed local protocol validation. Correct the exact "
                    "validation_error in protocol_repair and return one complete replacement strategy. "
                    "Preserve the original pilot goal and compatible continuous_constraints. "
                    "Do not drop requirements just to reduce the number of decision_rules."
                )
            elif attempt:
                retry_note = " Return one compact complete v2 strategy, including priorities, decision_rules and replan_when." if ExternalAgentChatApp._control_backend_name(self) == "jev_control" else (
                    " The previous tool arguments were truncated. Retry with exactly one compact stage, "
                    "one root baseline plus only necessary stage controls entries, vector on_complete, no "
                    "on_timeout when identical, and no optional feedback fields."
                )
            if is_skill and (repair is not None or attempt):
                retry_note = (
                    " Return a complete compact schema_version=3 atomic skill policy. Correct protocol_repair "
                    "when present. Preserve required skills, transitions, user targets and update semantics."
                )
            budget = min(
                first_budget
                * (CONTROL_PLANNER_TRUNCATION_RETRY_MULTIPLIER if attempt and repair is None else 1),
                MAX_CONTROL_PLANNER_MAX_TOKENS,
            )
            attempt_started = time.monotonic()
            request_payload = payload
            if repair is not None:
                request_payload = {**payload, "protocol_repair": repair}
                # A repair uses fresh measurements but keeps the original task replacement identity.
                fresh_context = self._build_state_context()
                if is_jev:
                    fresh_context = XPLANE_DOMAIN.filter_context(fresh_context, tuple(XPLANE_DOMAIN.context_groups), planning=True)
                request_payload["state_context"] = _compact_control_planner_state_context(fresh_context)
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system + retry_note},
                        *knowledge,
                        {"role": "user", "content": json.dumps(request_payload, ensure_ascii=False)},
                    ],
                    tools=control_tools,
                    tool_choice={"type": "function", "function": {"name": tool_name}},
                    temperature=0.0,
                    max_tokens=budget,
                    timeout=remaining_s,
                    **self._model_request_overrides(),
                )
            except Exception as exc:
                raise RuntimeError(
                    f"control planner request failed: {type(exc).__name__}"
                ) from exc
            response_received = time.monotonic()
            request_latency_ms = int((response_received - attempt_started) * 1000.0)
            if response_received > deadline:
                self._log_terminal(
                    "[control_planner_late_response] "
                    f"attempt={attempt + 1} latency_ms={request_latency_ms} "
                    f"overrun_ms={int((response_received - deadline) * 1000.0)}"
                )
            try:
                choice = response.choices[0]
                message = choice.message
            except (AttributeError, IndexError, TypeError) as exc:
                raise RuntimeError("control planner returned a malformed response") from exc
            finish_reason = getattr(choice, "finish_reason", None)
            reasoning = getattr(message, "reasoning_content", "") or ""
            if reasoning:
                self._log_terminal(
                    f"[control_planner_reasoning_suppressed] chars={len(reasoning)}"
                )
            calls = getattr(message, "tool_calls", None) or []
            try:
                called_tool_name = calls[0].function.name if len(calls) == 1 else None
            except (AttributeError, TypeError) as exc:
                raise RuntimeError("control planner returned a malformed tool call") from exc
            if len(calls) != 1 or called_tool_name != tool_name:
                if retry_enabled and attempt + 1 < attempts and finish_reason == "length":
                    self._log_terminal(
                        "[control_planner_retry] reason=missing_truncated_tool_call "
                        f"attempt={attempt + 1} finish_reason={finish_reason} budget={budget}"
                    )
                    continue
                raise RuntimeError(
                    f"control planner returned no valid {tool_name} call; "
                    f"finish_reason={finish_reason}"
                )
            argument_text = getattr(calls[0].function, "arguments", None) or "{}"
            self._log_terminal(
                "[control_planner_response] "
                f"attempt={attempt + 1} finish_reason={finish_reason} "
                f"argument_chars={len(argument_text)} budget={budget} "
                f"latency_ms={request_latency_ms}"
            )
            try:
                arguments = parse_tool_arguments_object(argument_text)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                error_position = getattr(exc, "pos", None)
                truncated = _is_likely_truncated_tool_json(
                    argument_text,
                    exc,
                    finish_reason,
                )
                if retry_enabled and attempt + 1 < attempts and truncated:
                    self._log_terminal(
                        "[control_planner_retry] reason=truncated_tool_json "
                        f"attempt={attempt + 1} finish_reason={finish_reason} "
                        f"argument_chars={len(argument_text)} json_error_pos={error_position} "
                        f"budget={budget}"
                    )
                    continue
                raise RuntimeError(
                    "control planner returned invalid tool JSON; "
                    f"finish_reason={finish_reason} argument_chars={len(argument_text)} "
                    f"json_error_pos={error_position}"
                ) from exc
            if is_jev:
                try:
                    if is_skill and arguments.get("update") == "defer":
                        from agent_core.flight_skills import validate_defer
                        if payload.get("internal_review"):
                            raise ValueError("defer is only valid for a user request")
                        arguments = validate_defer(arguments)
                    elif is_skill and arguments.get("update") == "keep":
                        from agent_core.flight_skills import validate_keep
                        if not payload.get("internal_review"):
                            raise ValueError("keep is only valid for internal review")
                        arguments = validate_keep(arguments)
                    else:
                        parse_jev_goal(arguments)
                        if is_skill and not payload.get("internal_review"):
                            from agent_core.flight_skills import bind_request_targets
                            arguments = bind_request_targets(arguments, payload["request_reference"])
                            validate = getattr(getattr(self.tools, "control_runtime", None), "validate_proposal", None)
                            if callable(validate):
                                validate(parse_jev_goal(arguments))
                except (TypeError, ValueError) as exc:
                    repair = {"validation_error": str(exc), "rejected_arguments": arguments}
                    self._log_terminal("[control_planner_validation_failed] " + json.dumps(
                        {"attempt": attempt + 1, **repair}, ensure_ascii=False))
                    if attempt + 1 < attempts:
                        # One bounded repair, sharing the existing two-attempt ceiling with truncation retries.
                        self._log_terminal("[control_planner_retry] reason=invalid_jev_goal")
                        continue
                    raise RuntimeError(f"control planner strategy validation failed: {exc}") from exc
            return arguments
        raise RuntimeError("control planner retry loop exhausted")

    def _jev_update_failed_reply(self, state_context: dict[str, Any], error: str) -> str:
        read_status = getattr(self.tools, "control_status", None)
        control = read_status() if callable(read_status) else state_context.get("control") or {}
        task = control.get("task") or {}
        active = control.get("active_plan") or {}
        remains_active = bool(active) and bool(task.get("valid", True))
        description = str(task.get("description") or active.get("objective") or "")[:160]
        self._log_terminal("[control_update_failed] " + json.dumps({
            "error": error, "active_plan_id": active.get("plan_id"),
            "active_task": task, "active_objective": active.get("objective"),
            "previous_strategy_retained": remains_active, "mode": control.get("mode"),
        }, ensure_ascii=False))
        if self._current_voice_lang() == "en":
            return (f"New goal was not applied. Current strategy remains: {description}." if remains_active
                    else "New goal was not applied; there is no active control strategy.")
        return (f"\u65b0\u76ee\u6807\u672a\u751f\u6548\uff1b\u5f53\u524d\u4ecd\u4fdd\u7559\u539f\u7b56\u7565\uff1a{description}\u3002" if remains_active
                else "\u65b0\u76ee\u6807\u672a\u751f\u6548\uff1b\u5f53\u524d\u6ca1\u6709\u6d3b\u52a8\u63a7\u5236\u7b56\u7565\u3002")

    def _new_user_request(self, prompt: str, *, context=None, request_id=None):
        requests = getattr(self, "_user_requests", None)
        if requests is None:
            self._user_requests = requests = {}
        request_id = request_id or "request-" + uuid.uuid4().hex
        if request_id in requests:
            return requests[request_id]
        context = context if context is not None else self._build_state_context()
        latest = context.get("latest") or {}
        control = context.get("control") or {}
        active = control.get("active_plan") or {}
        stage = next((s for s in active.get("stages", []) if s["id"] == control.get("skill_stage")), {})
        heading = next((s["params"]["heading_deg"] for s in stage.get("skills", [])
                        if s["skill"] in {"heading_hold", "ground_track"}), None)
        request = {"request_id": request_id, "user_text": prompt, "received_at_s": time.time(),
                   "heading_magnetic_deg": latest.get("heading_magnetic_deg"), "previous_heading_deg": heading,
                   "previous_targets": {s["skill"]: dict(s["params"]) for s in stage.get("skills", [])}}
        suspended = (control.get("intervention") or {}).get("suspended_task")
        if suspended:
            saved_plan = suspended.get("plan") or {}
            request["suspended_reference"] = {
                "plan_id": saved_plan.get("plan_id"), "stage_id": suspended.get("stage_id"),
                "targets_by_stage": {s["id"]: {item["skill"]: dict(item["params"]) for item in s["skills"]}
                                     for s in saved_plan.get("stages", [])},
            }
        requests[request_id] = request
        self._log_terminal("[user_request] " + json.dumps(request, ensure_ascii=False))
        return request

    def _run_initial_control_planner(
        self, user_prompt: str, *, interaction_decision: JevRoutingDecision | None = None, request_id=None,
    ) -> tuple[str, str, list[str], list[str]]:
        state_context = self._build_state_context()
        request = ExternalAgentChatApp._new_user_request(self, user_prompt, context=state_context, request_id=request_id)
        if "applied_reply" in request:
            self._log_terminal("[request_duplicate] " + request["request_id"])
            return request["applied_reply"]
        if interaction_decision is not None:
            state_context = interaction_decision.filter_context(state_context, planning=True)
        backend = ExternalAgentChatApp._control_backend_name(self)
        tool_name = ExternalAgentChatApp._control_tool_name(self)
        system = ExternalAgentChatApp._control_planner_prompt(self, hidden=False)
        if backend == "jev_control":
            state_context = XPLANE_DOMAIN.filter_context(state_context, tuple(XPLANE_DOMAIN.context_groups), planning=True)
        current_task = (state_context.get("control") or {}).get("task") or {}
        current_generation = (
            current_task.get("generation")
            if current_task and bool(current_task.get("valid", True))
            else None
        )
        profile_context = state_context.get("aircraft_profile")
        if isinstance(profile_context, dict):
            profile_context = dict(profile_context)
            reactive_context = profile_context.get("reactive_policy")
            profile_context["reactive_policy"] = {
                "tuning_id": (
                    reactive_context.get("tuning_id")
                    if isinstance(reactive_context, dict)
                    else None
                )
            }
        previous_task = (
            {
                key: current_task.get(key)
                for key in ("task_id", "description", "generation")
                if current_task.get(key) is not None
            }
            if current_task
            else None
        )
        payload = {
            "request_reference": {k: v for k, v in request.items() if k != "applied_reply"},
            "pilot_update": user_prompt,
            "task": {
                "description": user_prompt,
                "replaces_generation": current_generation,
            },
            "previous_task": previous_task,
            "aircraft_profile": profile_context,
            "state_context": _compact_control_planner_state_context(state_context),
        }
        if backend == "jev_control":
            payload["previous_strategy"] = (state_context.get("control") or {}).get("active_plan")
            payload["task_update"] = interaction_decision.task_update if interaction_decision else "unspecified"
        if interaction_decision is not None:
            payload["context_selection"] = interaction_decision.to_dict()
            payload["dialogue_history"] = list(interaction_decision.history)
        try:
            arguments = ExternalAgentChatApp._request_control_sequence(
                self,
                system=system,
                payload=payload,
                timeout_s=getattr(self, "_control_planner_timeout_s", DEFAULT_CONTROL_PLANNER_TIMEOUT_S),
            )
        except RuntimeError as exc:
            self._log_terminal(
                f"[initial_control_planner_rejected] {type(exc).__name__}: {exc}"
            )
            if backend == "jev_control":
                reply = ExternalAgentChatApp._jev_update_failed_reply(self, state_context, str(exc))
                return reply, reply[:90], [f"Tool {tool_name}: FAILED"], []
            has_current_policy = bool(
                (state_context.get("control") or {}).get("active_plan") or {}
            )
            if self._current_voice_lang() == "en":
                reply = (
                    "No valid new control policy was generated; the current policy is unchanged."
                    if has_current_policy
                    else "No valid control policy was generated, so no new command was written."
                )
            else:
                reply = (
                    "未生成有效的新控制策略；当前策略保持不变。"
                    if has_current_policy
                    else "未生成有效的控制策略，因此没有写入新的控制指令。"
                )
            return reply, reply[:90], [f"Tool {tool_name}: FAILED"], []
        if backend == "jev_control" and arguments.get("update") == "defer":
            reply = arguments["reason"]
            self._log_terminal("[control_request_deferred] " + json.dumps({
                "request_id": request["request_id"], "reason": reply, "control_changed": False,
                "replaces_generation": current_generation}, ensure_ascii=False))
            response = (reply, reply[:90], [f"Tool {tool_name}: DEFERRED"], [])
            request["applied_reply"] = response
            return response
        replace_task = getattr(self.tools, "replace_control_task", None)
        if callable(replace_task):
            result = replace_task(
                user_prompt,
                arguments,
                source="control_planner",
                expected_current_generation=current_generation,
            )
        else:
            # Do not clear a running task before its replacement is validated.
            result = {
                "ok": False,
                "error": "atomic_task_replace_unavailable",
            }
        self._log_terminal(
            "[initial_control_artifact] "
            + json.dumps({"backend": backend, "request_id": request["request_id"], **result}, ensure_ascii=False)
        )
        ok = bool(result.get("ok"))
        if not ok and backend == "jev_control":
            reply = ExternalAgentChatApp._jev_update_failed_reply(
                self, state_context, str(result.get("detail") or result.get("error")))
            return reply, reply[:90], [f"Tool {tool_name}: FAILED"], []
        mode = str(result.get("mode") or "")
        if self._current_voice_lang() == "en":
            if ok and backend == "jev_control":
                reply = ("Acknowledged. Preview only; I am not controlling the aircraft."
                         if mode == "shadow" else "Plan accepted; action execution and target arrival await feedback.")
            elif ok and backend == "reactive_policy" and mode == "shadow":
                reply = "Feedback policy generated. Shadow mode is active, so no command was written to the aircraft."
            elif ok and backend == "reactive_policy":
                reply = "Feedback policy accepted and running locally against live aircraft state."
            elif ok and backend == "timed_code" and mode == "shadow":
                reply = "Timed control program generated. Shadow mode is active, so no command was written to the aircraft."
            elif ok and backend == "timed_code":
                reply = "Timed control program accepted and running. I will continue replanning toward the target."
            elif ok and mode == "shadow":
                reply = "Control plan generated. Shadow mode is active, so no command was written to the aircraft."
            elif ok:
                reply = "Control plan accepted and running. I will continue replanning toward the target."
            else:
                reply = f"Control artifact was not executed: {result.get('error', 'unknown error')}."
        else:
            if ok and backend == "jev_control":
                reply = ("收到。当前仅预演，不会实际操纵飞机。"
                         if mode == "shadow" else "计划已接受；动作执行和目标到达以实际回读为准。")
            elif ok and backend == "reactive_policy" and mode == "shadow":
                reply = "反馈控制策略已生成；当前为影子模式，没有向飞机写入指令。"
            elif ok and backend == "reactive_policy":
                reply = "反馈控制策略已接受，正在根据实时飞机状态本地运行。"
            elif ok and backend == "timed_code" and mode == "shadow":
                reply = "定时控制程序已生成；当前为影子模式，没有向飞机写入指令。"
            elif ok and backend == "timed_code":
                reply = "定时控制程序已接受并开始执行，我会按需生成后续程序。"
            elif ok and mode == "shadow":
                reply = "控制计划已生成；当前为影子模式，没有向飞机写入指令。"
            elif ok:
                reply = "控制计划已接受并开始执行，我会持续续规划直到目标完成。"
            elif str(result.get("error") or "").startswith("invalid_"):
                reply = f"控制输出未通过协议校验：{result.get('detail', '结构或参数不合法')}。"
            else:
                reply = f"控制输出未执行：{result.get('error', '未知错误')}。"
        response = (reply, reply[:90], [f"Tool {tool_name}: {'OK' if ok else 'FAILED'}"], [])
        if ok:
            request["applied_reply"] = response
            request["applied_result"] = result
        return response

    def _run_hidden_control_replan(self, event: ControlSequenceRuntimeEvent, task_generation: int) -> None:
        replan_ok = False
        try:
            if ExternalAgentChatApp._control_backend_name(self) == "reactive_policy":
                self._log_terminal("[control_replan_discarded] reactive policy runs without hidden replanning")
                return
            state_context = self._build_state_context()
            active = (state_context.get("control") or {}).get("active_plan") or {}
            interaction_decision = None
            if ExternalAgentChatApp._control_backend_name(self) == "jev_control":
                # This is already an internal review request, not a new user intent to classify.
                state_context = XPLANE_DOMAIN.filter_context(
                    state_context, tuple(XPLANE_DOMAIN.context_groups), planning=True)
            elif getattr(self, "jev_router", None) is not None:
                interaction_decision = self.jev_router.route(
                    "Review the active long-term strategy. Trigger: " + event.reason,
                    state_context, self.state.history,
                )
                self._log_terminal("[jev_context_selection] " + json.dumps(interaction_decision.to_dict(), ensure_ascii=False))
                state_context = interaction_decision.filter_context(state_context, planning=True)
            predecessor_plan_id = str(event.plan_id or active.get("plan_id") or "")
            stage_revision = (state_context.get("control") or {}).get("stage_revision")
            system = ExternalAgentChatApp._control_planner_prompt(self, hidden=True)
            payload = {
                "task": (state_context.get("control") or {}).get("task"),
                "previous_plan": active,
                "aircraft_profile": state_context.get("aircraft_profile"),
                "state_context": _compact_control_planner_state_context(state_context),
            }
            if ExternalAgentChatApp._control_backend_name(self) == "jev_control":
                payload.pop("previous_plan", None)
                payload["previous_strategy"] = active
                payload["task_update"] = "review_progress"
                payload["internal_review"] = True
                payload["dialogue_history"] = [{**m, "instruction_status": "already_applied_context_only"}
                                               for m in self.state.history[-8:]]
                payload["applied_user_targets"] = active.get("user_targets", [])
                payload["request_id"] = active.get("request_id")
                payload["review_request"] = {"reason": event.reason, "details": event.details}
                payload["state_context"] = _compact_control_planner_state_context(
                    XPLANE_DOMAIN.filter_context(state_context, tuple(XPLANE_DOMAIN.context_groups), planning=True))
            if interaction_decision is not None:
                payload["context_selection"] = interaction_decision.to_dict()
                payload["dialogue_history"] = list(interaction_decision.history)
            arguments = ExternalAgentChatApp._request_control_sequence(
                self,
                system=system,
                payload=payload,
                timeout_s=(getattr(self, "_control_planner_timeout_s", DEFAULT_CONTROL_PLANNER_TIMEOUT_S)
                           if ExternalAgentChatApp._control_backend_name(self) == "jev_control"
                           else getattr(self, "_control_replan_timeout_s", 1.2)),
            )
            current_authorization = self.tools.control_runtime.current_task()
            current_status = self.tools.control_status()
            current_active = (current_status.get("active_plan") or {}).get("plan_id")
            if (
                current_authorization is None
                or current_authorization.generation != task_generation
                or current_active != predecessor_plan_id
                or stage_revision is not None and current_status.get("stage_revision") != stage_revision
            ):
                self._log_terminal(
                    "[control_replan_discarded] "
                    + json.dumps(
                        {
                            "reason": "task_or_plan_changed_during_request",
                            "event_plan_id": predecessor_plan_id,
                            "active_plan_id": current_active,
                            "request_generation": task_generation,
                            "current_generation": None if current_authorization is None else current_authorization.generation,
                        },
                        ensure_ascii=False,
                    )
                )
                return
            result = ExternalAgentChatApp._submit_control_artifact(
                self,
                arguments,
                expected_task_generation=task_generation,
                predecessor_plan_id=predecessor_plan_id or None,
                replace_active=True,
                **({"expected_stage_revision": stage_revision} if stage_revision is not None else {}),
            )
            tag = "control_replan_discarded" if result.get("error") in {
                "stale_task_generation",
                "stale_predecessor_plan",
                "stale_stage_revision",
            } else "control_replan_result"
            self._log_terminal(f"[{tag}] " + json.dumps(result, ensure_ascii=False))
            replan_ok = bool(result.get("ok"))
            if result.get("disposition") == "kept":
                self._control_replan_seen.discard((str(event.task_id), str(event.plan_id or ""), event.reason))
        except Exception as exc:
            self._log_terminal(f"[control_replan_error] {type(exc).__name__}: {exc}")
        finally:
            if ExternalAgentChatApp._control_backend_name(self) == "jev_control" and not replan_ok:
                self._control_replan_seen.discard((str(event.task_id), str(event.plan_id or ""), event.reason))
                self.tools.control_runtime.replan_failed(event.plan_id)
            with self._control_replan_lock:
                self._control_replan_inflight = False

    def _exception_control_available(self, event):
        if ((event.semantic_context or {}).get("decision") or {}).get("choice") == "communicate":
            return False
        context = (event.semantic_context or {}).get("context") or {}
        runtime = getattr(self.tools, "control_runtime", None)
        return (getattr(runtime, "supports_skill_policy", False)
                and bool((context.get("control") or {}).get("active_plan"))
                and os.getenv("JEV_EXCEPTION_CONTROL", "1").strip().lower() in {"1", "true", "yes", "on"})

    def _request_exception_assessment(self, event):
        context = self._build_state_context()
        reference = execution_reference(context)
        messages = [
            {"role": "system", "content": exception_prompt() + "\n" + XPLANE_DOMAIN.description + (
                " Respond in English." if self._current_voice_lang() == "en" else " Respond in Chinese.")},
            *ExternalAgentChatApp._domain_knowledge_messages(self, "exception_assessment"),
            {"role": "user", "content": json.dumps({
                "historical_trigger": {key: event.semantic_context.get(key) for key in
                                       ("timestamp_s", "decision", "previous_notification", "previous_observation")},
                "previous_spoken_alert": getattr(self, "_last_proactive_reply", None),
                "initial_response_result": event.semantic_context.get("initial_response"),
                "current_context": context}, ensure_ascii=False)},
        ]
        self._log_terminal("[exception_assessment_request] " + json.dumps({
            "timestamp_s": time.time(), "reference": reference, "context": context}, ensure_ascii=False))
        started = time.monotonic()
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.1,
            max_tokens=DEFAULT_CONTROL_PLANNER_MAX_TOKENS, timeout=DEFAULT_CONTROL_PLANNER_TIMEOUT_S,
            tools=[exception_tool_schema()], tool_choice={"type": "function", "function": {"name": EXCEPTION_TOOL}},
            **self._model_request_overrides())
        calls = response.choices[0].message.tool_calls or []
        if len(calls) != 1 or calls[0].function.name != EXCEPTION_TOOL:
            raise ValueError("exception assessment returned no valid tool call")
        assessment = parse_exception_response(parse_tool_arguments_object(calls[0].function.arguments))
        self._log_terminal("[exception_assessment] " + json.dumps({
            "timestamp_s": time.time(), "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "reference": reference, "assessment": assessment}, ensure_ascii=False))
        return assessment, reference

    def _apply_exception_assessment(self, assessment, reference):
        if assessment["action"] != "intervene":
            return None
        result = self.tools.control_runtime.interrupt(parse_jev_goal(assessment["policy"]),
            reason=assessment["reason"], evidence=assessment["evidence"], **reference)
        self._log_terminal("[exception_intervention_result] " + json.dumps({
            "timestamp_s": time.time(), **result}, ensure_ascii=False))
        return result

    def _build_proactive_messages(self, event: ProactiveEvent, *, context=None) -> list[dict[str, str]]:
        if event.semantic_context is not None:
            return [
                {"role": "system", "content": (
                    "Decide whether speaking NOW helps the partner. You may call speak_to_user once, "
                    "or return silently without a tool call. A watchdog referral is not an instruction to speak. "
                    "Consider the task, latest observations, previous notice and any standing supervision brief "
                    "(later amendments override earlier conflicting instructions). Honor explicit requests for "
                    "milestones, tolerances and duration. Distinguish approaching from maintaining a goal, "
                    "a developing deviation from one already being corrected. Use the timestamps; if evidence "
                    "does not cover the requested duration, don't claim that it does. Routine unrequested "
                    "progress, expected transitions and repeated issues need no announcement. "
                    "Read recent_dialogue and communication.last_reply: ordinary answers count as "
                    "notices too. Do not repeat an answer just delivered to the user. Reuse the same "
                    "communication topic only for the SAME affected quantity/capability and issue. "
                    "An airspeed problem, altitude capture problem and loss of attitude control are "
                    "different issues, not one task-wide topic. Reuse does not mean forcing every "
                    "new concern into the previous topic. "
                    "A numerical update, continuing correction or mild fluctuation is repeat, not escalation. "
                    "Escalation requires substantially changed urgency or a different necessary action. "
                    "Resolved means the underlying issue is resolved, not just starting to improve. "
                    "Use improving while recovery is underway or the desired condition is not yet met; "
                    "resolved must have routine urgency, not an active warning. "
                    "Before advising, compare the latest measured state against the desired end state "
                    "and ask whether current motion is toward or away from it. An earlier direction "
                    "of travel is not a permanent goal; returning toward a target is not automatically "
                    "a failure. Never advise movement away from the desired state simply to undo a "
                    "recent reversal. If unsure, describe the deviation rather than inventing an action. "
                    "goal_comparisons is computed from the user's extracted targets and current "
                    "measurements. Copy every id/relation into goal_checks before speaking, and ensure "
                    "the message agrees with those relations. above means the current number is larger, "
                    "not below; movement toward a lower target is not automatically an error. "
                    "Do not reinterpret an equal target as 'at least'. These are numeric comparisons, "
                    "not evidence of a stable hold, a completed procedure or a diagnosis. "
                    "Configured profile limits describe this agent's operating envelope, not certified "
                    "aircraft limits. Do not present them as physical maxima or a flight manual. "
                    "Do not list normal readings, invent control success, or output a long analysis. "
                    "Speak in one or two short sentences about the most important issue, not a stream "
                    "of instrument readings. Keep tool evidence to one brief sentence. "
                    "For a fault, name the observed indications and give one immediate recommended "
                    "response if warranted. For supervision, relate the measured behavior to the user's goal. "
                    "A model observation is supplementary; prefer measured evidence if they disagree. "
                    "Distinguish a suspected cause from a confirmed indication. Do not invent checklist values, "
                    "diagnose a fault from absent sensors, or claim any recommendation has been executed. "
                    "If the active strategy is no longer appropriate, say so; request pilot action rather than "
                    "silently promising an automatic emergency procedure. No control changes are available in this call. "
                    + XPLANE_DOMAIN.description + (
                    " Respond in English." if self._current_voice_lang() == "en" else " Respond in Chinese."))},
                {"role": "user", "content": json.dumps({
                    "request": "Choose whether to call the speech tool or stay silent.",
                    "previous_spoken_alert": getattr(self, "_last_proactive_reply", None),
                    "latest_context": context if context is not None else self._proactive_context(),
                    "decision": event.semantic_context.get("decision"),
                    "task_attention": event.semantic_context.get("task_attention"),
                    "observed_urgency": event.semantic_context.get("urgency", "routine"),
                    "previous_observation": event.semantic_context.get("previous_observation"),
                    "initial_response": event.semantic_context.get("initial_response")}, ensure_ascii=False)},
            ]
        system = (
            "你是 X-Plane 11 的副驾驶助手。\n"
            "你收到了一条监测系统主动触发的异常事件。\n"
            "Reply with both Chinese and English content.\n"
            "Only return JSON, and it must contain reply and overlay.\n"
            "reply: a concise bilingual alert plus the current recommended action.\n"
            "overlay：一句简短告警（最多90字符）。"
        )
        payload = {
            "event_type": event.event_type,
            "severity": event.severity,
            "phase": event.phase,
            "confidence": event.confidence,
            "risks": event.risks,
            "key_metrics": event.key_metrics,
            "triggered_at": event.triggered_at,
        }
        return [
            {"role": "system", "content": system},
            {"role": "system", "content": "proactive_event=" + json.dumps(payload, ensure_ascii=False)},
            {"role": "user", "content": "请生成主动座舱告警，并给出一条可执行建议。"},
        ]

    @staticmethod
    def _format_proactive_exec_summary(exec_result: dict[str, Any] | None) -> str:
        return ExternalAgentChatApp._format_proactive_exec_summary_for_lang(exec_result, lang="zh")

    @staticmethod
    def _format_proactive_exec_summary_for_lang(exec_result: dict[str, Any] | None, *, lang: str) -> str:
        if not exec_result:
            return "No automatic mitigation action was executed." if lang == "en" else "未执行自动缓解动作。"
        if exec_result.get("ok"):
            executed = exec_result.get("executed") or []
            if executed:
                joined = "、".join(map(str, executed))
                if lang == "en":
                    return f"Automatic mitigation executed: {joined}."
                return "已执行自动缓解动作：" + joined + "。"
            return "Automatic mitigation has started." if lang == "en" else "已触发自动缓解流程。"
        violations = exec_result.get("guard_violations") or []
        if violations:
            joined = "；".join(map(str, violations))
            if lang == "en":
                return f"Automatic mitigation was blocked by safety rules: {joined}."
            return "自动缓解动作被安全规则拦截：" + joined + "。"
        return "Automatic mitigation failed." if lang == "en" else "自动缓解动作执行失败。"

    @staticmethod
    def _looks_english(text: str) -> bool:
        if not text:
            return False
        letters = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return letters > 12 and cjk == 0

    @staticmethod
    def _fallback_cn_proactive_reply(event: ProactiveEvent) -> tuple[str, str]:
        metrics = event.key_metrics or {}
        phase = event.phase
        risk = event.event_type
        airspeed = metrics.get("airspeed_kts")
        vvi = metrics.get("vertical_speed_fpm")
        if risk == "stall_risk":
            reply = f"检测到失速风险（阶段：{phase}）。建议立即加油门并轻微下俯，优先恢复空速。"
            overlay = "主动告警：失速风险，立即恢复空速。"
        elif risk == "overspeed_risk":
            reply = f"检测到超速风险（阶段：{phase}）。建议立即减油门并适度放出速度刹车。"
            overlay = "主动告警：超速风险，立即减速。"
        elif risk == "unstable_approach":
            reply = f"检测到进近不稳定（阶段：{phase}，V/S={vvi} fpm）。建议先稳住姿态，再修正下滑率。"
            overlay = "主动告警：进近不稳定，先稳住姿态。"
        else:
            reply = (
                f"检测到异常风险（{risk}，阶段：{phase}，空速={airspeed} kt）。"
                "建议立即检查姿态与推力，执行稳定化操作。"
            )
            overlay = "主动告警：检测到异常风险。"
        return reply, overlay[:90]

    def _build_proactive_bilingual_reply(self, event: ProactiveEvent, proactive_exec: dict[str, Any] | None) -> tuple[str, str, str]:
        exec_cn = ExternalAgentChatApp._format_proactive_exec_summary_for_lang(proactive_exec, lang="zh")
        exec_en = ExternalAgentChatApp._format_proactive_exec_summary_for_lang(proactive_exec, lang="en")
        cn_core, overlay = ExternalAgentChatApp._fallback_cn_proactive_reply(event)
        risk = event.event_type
        phase = event.phase
        metrics = event.key_metrics or {}
        airspeed = metrics.get("airspeed_kts")
        vvi = metrics.get("vertical_speed_fpm")
        if risk == "stall_risk":
            en_core = f"Stall risk detected (phase: {phase}). Add thrust and lower the nose slightly to recover airspeed."
        elif risk == "overspeed_risk":
            en_core = f"Overspeed risk detected (phase: {phase}). Reduce thrust and deploy speedbrake as needed."
        elif risk == "unstable_approach":
            en_core = f"Unstable approach detected (phase: {phase}, V/S={vvi} fpm). Stabilize attitude first, then correct the descent path."
        else:
            en_core = (
                f"An abnormal risk was detected ({risk}, phase: {phase}, airspeed={airspeed} kt). "
                "Check attitude and thrust immediately, then stabilize the aircraft."
            )
        if exec_cn:
            cn_core = exec_cn + "\n" + cn_core
        if exec_en:
            en_core = exec_en + " " + en_core
        return f"中文：{cn_core}", f"English: {en_core}", overlay

    def _build_proactive_voice_alert(self, event: ProactiveEvent, proactive_exec: dict[str, Any] | None, *, lang: str) -> str:
        metrics = event.key_metrics or {}
        phase = event.phase
        risk = event.event_type
        airspeed = ExternalAgentChatApp._format_spoken_number(metrics.get("airspeed_kts"), decimals=0)
        vvi = ExternalAgentChatApp._format_spoken_number(metrics.get("vertical_speed_fpm"), decimals=0)
        exec_text = ExternalAgentChatApp._format_proactive_exec_summary_for_lang(proactive_exec, lang=lang)
        if lang == "en":
            if risk == "stall_risk":
                core = f"Stall risk detected in {phase}. Add thrust and lower the nose slightly to recover airspeed."
            elif risk == "overspeed_risk":
                core = f"Overspeed risk detected in {phase}. Reduce thrust and deploy speedbrake as needed."
            elif risk == "unstable_approach":
                core = f"Unstable approach detected in {phase}. Stabilize attitude first, then correct the descent path."
            else:
                core = f"Abnormal risk detected in {phase}. Airspeed about {airspeed} knots. Check attitude and thrust now."
        else:
            if risk == "stall_risk":
                core = f"检测到失速风险，阶段 {phase}。请立即加油门并轻微下俯，恢复空速。"
            elif risk == "overspeed_risk":
                core = f"检测到超速风险，阶段 {phase}。请立即减油门，并按需放出速度刹车。"
            elif risk == "unstable_approach":
                core = f"检测到进近不稳定，阶段 {phase}，垂直速度约 {vvi}。请先稳住姿态，再修正下滑率。"
            else:
                core = f"检测到异常风险，阶段 {phase}，空速约 {airspeed} 节。请立即检查姿态与推力。"
        if exec_text:
            return f"{exec_text} {core}" if lang == "en" else f"{exec_text}{core}"
        return core

    def _run_proactive_worker(self) -> None:
        while not self._stop_background.is_set():
            try:
                event = self.proactive_events.get(timeout=0.5)
            except queue.Empty:
                continue
            reviewed = delivery_scheduled = False
            try:
                request_started = time.monotonic()
                if event.semantic_context is not None and not self._current_speech_event(event):
                    reviewed = True
                    self._log_terminal("[proactive_suppressed] superseded_supervision")
                    continue
                if event.semantic_context is not None and (
                        getattr(self, "_voice_ptt_pressed", False) or getattr(self, "fast_inflight", False)
                        or getattr(self, "llm_inflight", False)):
                    continue
                self.proactive_inflight = True
                communication_revision = self.communication.snapshot(self.supervision.snapshot()["revision"])["revision"]
                proactive_exec: dict[str, Any] | None = None
                exception_mode = event.semantic_context is not None and self._exception_control_available(event)
                reference = None
                if exception_mode:
                    payload, reference = self._request_exception_assessment(event)
                else:
                    semantic = event.semantic_context is not None
                    if semantic:
                        payload = self._request_proactive_speech(event)
                    else:
                        response = self.client.chat.completions.create(
                            model=self.model, messages=self._build_proactive_messages(event),
                            temperature=0.2, max_tokens=320, timeout=self._chat_timeout_s,
                            **self._model_request_overrides())
                        content = response.choices[0].message.content or ""
                if event.semantic_context is not None:
                    if not exception_mode and communication_revision != self.communication.snapshot(
                            self.supervision.snapshot()["revision"])["revision"]:
                        reviewed = True
                        self._log_terminal("[proactive_suppressed] newer_communication")
                        continue
                    if not self._current_speech_event(event):
                        reviewed = True
                        self._log_terminal("[proactive_suppressed] superseded_supervision")
                        continue
                    if exception_mode and reference != execution_reference({"control": self.tools.control_runtime.status()}):
                        self._log_terminal("[proactive_suppressed] stale_exception_result")
                        continue
                    reply, overlay = payload.get("reply", ""), payload.get("overlay", "")
                    if (payload.get("notify") is not True or not isinstance(reply, str) or not reply.strip()
                            or not isinstance(overlay, str)):
                        reviewed = payload.get("notify") is False
                        self._log_terminal("[proactive_suppressed] no_new_actionable_issue")
                        continue
                    if (getattr(self, "_voice_ptt_pressed", False)
                            or getattr(self, "_last_voice_input_started", 0) > request_started
                            or getattr(self, "fast_inflight", False) or getattr(self, "llm_inflight", False)):
                        self._log_terminal("[proactive_suppressed] user_turn_has_priority")
                        continue
                    if exception_mode:
                        proactive_exec = self._apply_exception_assessment(payload, reference)
                        self._log_terminal("[initial_response_refinement] " + json.dumps({
                            "initial_response": event.semantic_context.get("initial_response"),
                            "action": payload["action"], "reference": reference,
                            "result": proactive_exec, "timestamp_s": time.time()}, ensure_ascii=False))
                        if proactive_exec is not None:
                            en = self._current_voice_lang() == "en"
                            if proactive_exec.get("error", "").startswith("stale_"):
                                self._log_terminal("[proactive_suppressed] stale_exception_result")
                                continue
                            if not proactive_exec.get("ok"):
                                reply += (" Automatic intervention was not applied; take manual control." if en else
                                          " 自动处置未生效，请人工接管。")
                            elif proactive_exec.get("mode") != "active":
                                reply += (" Preview only; no aircraft commands were written." if en else
                                          " 当前仅为预演，没有写入飞机操控。")
                            else:
                                reply += (" Original task suspended; intervention plan accepted." if en else
                                          " 已暂停原任务并提交处置计划。")
                    self._log_terminal("[proactive_assessment] " + json.dumps({
                        "event_timestamp_s": event.semantic_context.get("timestamp_s"),
                        "assessment_timestamp_s": time.time(), "notify": True,
                        "reply": reply, "overlay": overlay,
                        "evidence": payload.get("evidence"),
                        "topic": payload.get("topic"), "change": payload.get("change"),
                        "urgency": payload.get("urgency"), "goal_checks": payload.get("goal_checks"),
                        "control_changed": bool(proactive_exec and proactive_exec.get("ok")
                                                and proactive_exec.get("mode") == "active"),
                        "intervention_result": proactive_exec,
                    }, ensure_ascii=False))
                else:
                    reply, overlay = parse_agent_payload(content)
                if event.semantic_context is None and self._looks_english(reply):
                    reply, overlay = self._fallback_cn_proactive_reply(event)
                if event.semantic_context is None:
                    reply_cn, reply_en, overlay = self._build_proactive_bilingual_reply(event, proactive_exec)
                    reply = reply_cn + "\n" + reply_en
                self.last_llm_ok_at = time.time()
                self.last_llm_error = None
                voice_alert = (reply if event.semantic_context is not None else
                               self._build_proactive_voice_alert(event, proactive_exec, lang=self._current_voice_lang()))
                origin = "exception_review" if exception_mode else ("speak_to_user" if event.semantic_context is not None else "legacy_alert")
                topic = payload.get("topic") if event.semantic_context is not None else None
                change = payload.get("change", "new") if event.semantic_context is not None else "new"
                urgency = payload.get("urgency", "caution") if event.semantic_context is not None else "caution"
                def deliver(e=event, text=reply, display=overlay, voice=voice_alert, source=origin,
                            started=request_started, subject=topic, update=change, priority=urgency,
                            revision=communication_revision):
                    sent = False
                    current = e.semantic_context is None or self._current_speech_event(e)
                    if source == "speak_to_user":
                        current = current and revision == self.communication.snapshot(
                            self.supervision.snapshot()["revision"])["revision"]
                    handled = not current
                    try:
                        if e.semantic_context is None or (current and not (getattr(self, "_voice_ptt_pressed", False)
                                or getattr(self, "_last_voice_input_started", 0) > started
                                or getattr(self, "llm_inflight", False) or getattr(self, "fast_inflight", False))):
                            sent = self._deliver_proactive_speech(text, display, started, source=source,
                                                                 voice_text=voice, topic=subject, change=update,
                                                                 urgency=priority)
                            handled = True
                            if sent and e.semantic_context is not None:
                                e.semantic_context["spoken_message"] = text
                    finally:
                        if e.semantic_context is not None:
                            self.proactive_watchdog.complete_notification(e.semantic_context, notified=sent, reviewed=handled and not sent)
                self.root.after(0, deliver)
                delivery_scheduled = True
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self.last_llm_error = err
                self._log_terminal(f"[proactive_error] {err}")
            finally:
                if event.semantic_context is not None and not delivery_scheduled:
                    self.proactive_watchdog.complete_notification(
                        event.semantic_context, notified=False, reviewed=reviewed)
                self.proactive_inflight = False
                self.proactive_events.task_done()

    def _request_proactive_speech(self, event):
        context = self._proactive_context()
        comparisons = context.get("goal_comparisons", [])
        messages = self._build_proactive_messages(event, context=context)
        for attempt in range(2):
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.1, max_tokens=512,
                timeout=self._chat_timeout_s, tools=[SPEAK_SCHEMA], tool_choice="auto",
                **self._model_request_overrides())
            try:
                payload = read_speech_choice(response.choices[0], goal_comparisons=comparisons,
                                             minimum_urgency=event.semantic_context.get("urgency", "routine"))
                if payload.get("notify") and comparisons:
                    check = check_speech_grounding(self.jev_router.client, payload, context)["answers"]["consistency"]
                    self._log_terminal("[proactive_grounding_check] " + json.dumps(check, ensure_ascii=False))
                    if check["choice"] != "accept":
                        raise ValueError("message or advice contradicts computed target relations or recovery status")
                return payload
            except ValueError as exc:
                self._log_terminal("[proactive_validation_failed] " + json.dumps({
                    "attempt": attempt + 1, "error": str(exc), "goal_comparisons": comparisons}, ensure_ascii=False))
                if attempt or response.choices[0].finish_reason != "tool_calls":
                    raise
                messages.append({"role": "user", "content": (
                    "Your previous tool candidate was rejected: " + str(exc) +
                    ". Correct it using the supplied measurements and urgency, or remain silent. "
                    "Never emit advice contradicting goal_comparisons.")})

    def _bind_monitoring_targets(self, brief):
        fields = {name: description for name, description in XPLANE_DOMAIN.readout_fields.items()
                  if name != "flight_state"}
        messages = [
            {"role": "system", "content": (
                "Extract only explicit numeric monitoring targets from the ordered supervision instructions. "
                "Later conflicting instructions override earlier ones; compatible constraints remain. "
                "Use equal for reaching and maintaining a value, minimum/maximum only for explicit bounds. "
                "Extract the desired end state, not intermediate transition values, physical limits, "
                "a generic recommended speed or values from observed state. Do not invent tolerances: "
                "use null if not specified. Convert stated units to the field units when unambiguous. "
                "Return an empty list for nonnumeric or ambiguous goals. This grants no control authority. "
                + XPLANE_DOMAIN.description)},
            {"role": "user", "content": json.dumps({"supervision": brief, "fields": fields}, ensure_ascii=False)},
        ]
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0, max_tokens=512,
            timeout=self._chat_timeout_s, tools=[target_tool_schema(fields)],
            tool_choice={"type": "function", "function": {"name": TARGET_TOOL}},
            **self._model_request_overrides())
        choice = response.choices[0]
        calls = choice.message.tool_calls or []
        if choice.finish_reason != "tool_calls" or len(calls) != 1 or calls[0].function.name != TARGET_TOOL:
            raise ValueError("monitoring target extraction returned no complete tool call")
        targets = parse_targets(parse_tool_arguments_object(calls[0].function.arguments), fields)
        accepted = self.supervision.bind_targets(brief["revision"], targets)
        self._log_terminal("[supervision_targets] " + json.dumps({
            "revision": brief["revision"], "accepted": accepted, "targets": targets}, ensure_ascii=False))

    def _handle_supervision(self, decision, text):
        en = self._current_voice_lang() == "en"
        if decision.route == "end_supervision":
            brief = self.supervision.change()
            reply = "Goal monitoring ended; anomaly monitoring remains on." if en else "已停止该目标的提醒，异常监测仍在运行。"
        else:
            if decision.route == "handover_and_supervise" and self.tools.control_runtime.current_task() is not None:
                self.tools.control_runtime.request_cancel(source="handover_and_supervise")
            brief = self.supervision.change(text, amend=decision.task_update != "replace_goal")
            reply = "Monitoring instructions noted." if en else "已记下监督要求，需要时我会提醒你。"
            try:
                self._bind_monitoring_targets(brief)
            except Exception as exc:
                self._log_terminal(f"[supervision_targets_error] {type(exc).__name__}: {exc}")
                reply += (" Numeric goal checking is unavailable; monitoring uses your original instructions."
                          if en else " 数值目标暂未解析成功，将依据原指令进行监督。")
            brief = self.supervision.snapshot()
        self._log_terminal("[supervision_updated] " + json.dumps(brief, ensure_ascii=False))
        return FastPathDecision(True, decision.route, reply, reply)

    def _proactive_context(self):
        ctx = XPLANE_DOMAIN.filter_context(self._build_state_context(), tuple(XPLANE_DOMAIN.context_groups), planning=True)
        observer = getattr(self, "partner_observer", None)
        if observer is not None:
            facts = observer.latest_interpretation()
            if facts:
                ctx["partner_interpretation"] = facts
        last = getattr(self, "_last_proactive_reply", None)
        if last:
            ctx["last_message_to_partner"] = last
        ctx["communication"] = self.communication.snapshot(self.supervision.snapshot()["revision"])
        ctx["recent_dialogue"] = list(self.state.history[-RECENT_DIALOGUE_MESSAGES:])
        return ctx

    def _build_state_context(self) -> dict[str, Any]:
        # 兼容无样本场景，确保提示词始终有稳定结构
        latest = self.monitor.get_latest()
        if latest is None:
            return self.tools.planning_context({
                "available": False,
                "supervision": self.supervision.snapshot(),
                "goal_comparisons": self.supervision.comparisons(None),
                "error": self.monitor.get_last_error() or "no_samples",
                "phase": "unavailable",
                "confidence": 0.0,
                "evidence": ["no_samples"],
                "risks": [],
                "latest": None,
                "trend_10s": None,
                "trend_30s": None,
                "summary": None,
                "navigation": None,
                "control": self.tools.control_status(),
                "aircraft_profile": self.aircraft_profile.to_dict(),
            })

        win10 = self.monitor.get_window_sampled(10.0, max_hz=2.0)
        win30 = self.monitor.get_window_sampled(30.0, max_hz=2.0)
        situation = self.situation_engine.infer(latest, win10, win30)
        context = {
            "available": True,
            "supervision": self.supervision.snapshot(),
            "error": self.monitor.get_last_error(),
            **situation.to_prompt_dict(),
        }
        context["workflow"] = self.workflow_engine.infer_report(situation, latest).to_prompt_dict()
        context["control"] = self.tools.control_status()
        context["aircraft_profile"] = self.aircraft_profile.to_dict()
        context["summary"] = self.tools.state_summary.read()
        context["goal_comparisons"] = self.supervision.comparisons(context.get("latest"))
        return compact_model_context(self.tools.planning_context(context))

    def _update_workflow_bar(self, workflow: dict[str, Any] | None) -> None:
        if self.workflow_stage_var is None or self.workflow_step_var is None or self.workflow_next_var is None:
            return
        if not isinstance(workflow, dict):
            self.workflow_stage_var.set("SOP Stage: unavailable")
            self.workflow_step_var.set("Current Step: unavailable")
            self.workflow_next_var.set("Next: unavailable")
            return
        stage = str(workflow.get("stage_title") or workflow.get("stage_id") or "unknown")
        step = str(workflow.get("active_step_title") or "stage complete")
        next_stage = str(workflow.get("next_stage_title") or workflow.get("next_stage_id") or "none")
        self.workflow_stage_var.set(f"SOP Stage: {stage}")
        self.workflow_step_var.set(f"Current Step: {step}")
        self.workflow_next_var.set(f"Next: {next_stage}")

    def _build_strategy_context(self) -> dict[str, Any]:
        with self._strategy_lock:
            return {
                "version": self._strategy_version,
                "updated_at": self._strategy_updated_at,
                "delta": dict(self._strategy_delta),
            }

    def _build_messages(
        self, user_prompt: str, *, fast_decision: FastPathDecision | None = None,
        interaction_decision: JevRoutingDecision | None = None,
    ) -> list[dict[str, Any]]:
        # 构建首轮消息：系统约束 + 状态上下文 + 历史对话 + 当前输入
        state_context = self._build_state_context()
        if interaction_decision is not None:
            state_context = interaction_decision.filter_context(state_context)
        lang = self._current_voice_lang()
        backend = ExternalAgentChatApp._control_backend_name(self)
        tool_name = ExternalAgentChatApp._control_tool_name(self)
        if backend == "jev_control":
            control_contract = (
                f"Submit {tool_name} with a schema_version=2 LONG-TERM strategy: objective, ordered "
                "priorities, conditional decision_rules (id/when/intent), targets, guidance, "
                "replan_when, completion_criteria, review_after_s, stop_when_complete and configuration_options. "
                "Jev independently selects a tactical intent, then joint controls using refreshed observations. "
                "Specify continuing direction and tradeoffs, not only setpoints or a rigid stage sequence. "
                "You do not emit PID gains or precomputed controls.\n"
            )
            from agent_core.flight_skills import SKILL_PLANNER_PROMPT, skills_enabled
            if skills_enabled():
                control_contract = SKILL_PLANNER_PROMPT.replace(
                    "Output only the tool call.", "Use the tool for control; user-facing replies follow the dialogue contract.")
        elif backend == "reactive_policy":
            control_contract = (
                f"You may read aircraft state and submit a bounded feedback policy with {tool_name}.\n"
                "The local runtime reads live state on every tick, evaluates all eight channels in parallel, "
                "and advances stages on stable conditions or timeout.\n"
                "Use feedback laws for state targets and complete terminal vectors. Do not call a control tool "
                "without an authorized task.\n"
            )
        elif backend == "timed_code":
            control_contract = (
                f"You may submit only {tool_name} for control and only within state_context.control.task.\n"
                "Use complete eight-channel hold_for/ramp_for statements. This backend remains open loop and "
                "uses rolling continuation for unfinished tasks.\n"
            )
        else:
            control_contract = (
                f"You may submit only {tool_name} for control and only within state_context.control.task.\n"
                "A normal plan has 50 ticks at 10 Hz in pitch, roll, rudder, throttle, speedbrake, flaps, "
                "gear, parkbrake order. Coordinate all channels and use rolling continuation when needed.\n"
            )
        system = (
            "You are an aviation co-pilot assistant for X-Plane 11.\n"
            + control_contract
            + "Infer appropriate actions from the latest state, recent trend, active artifact, pilot task, "
            "and aviation knowledge.\n"
            "Use state_context.navigation for navigation instruments. If signal validity is false or "
            "unknown, report the indication unavailable; never interpret a raw zero deviation as capture.\n"
            "When there is no authorized task, provide advice or ask for explicit pilot authorization instead of calling control tools.\n"
            + (self._build_sop_prompt_section() if interaction_decision is None
               or interaction_decision.source != "jev" or "workflow" in interaction_decision.context_groups else "")
            + (
                "Respond in English. Keep wording concise, operational, and directly usable by the pilot.\n"
                if lang == "en"
                else "使用中文回复。措辞简洁、专业、面向座舱操作。\n"
            )
            + (
                "state_context.summary contains a 'token' field with recent flight trends:\n"
                "  [TREND 10s alt↑150ft(+900fpm) ias↓4kt ...] = recent 10s changes and rates.\n"
                "  [JUMP ias -12@9.0s] = sudden anomaly (airspeed drop, pitch excursion, etc.).\n"
                "Use this to understand recent dynamics and respond to changes the pilot may not have mentioned.\n"
                "If [JUMP ...] is present, proactively alert the pilot about the anomaly and recommend corrective action.\n\n"
                "The runtime validates the selected control protocol and reports X-Plane write failures.\n"
                "Do not output analysis, reasoning, preambles, or Markdown.\n"
                "After all needed tools are done, return one complete JSON object with exactly two fields:\n"
                "reply: at most two short operational sentences (max 120 Chinese characters or 240 English characters).\n"
                "overlay: one short sentence (max 90 characters) for the in-sim overlay.\n"
                "Finish the JSON before adding any optional detail; never emit partial JSON.\n"
                "When giving advice, use this format: action + one-sentence reason.\n"
                "Never suggest takeoff actions when phase is not ground_hold or takeoff_roll."
            )
        )
        msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if interaction_decision is not None:
            msgs.append({"role": "system", "content": "semantic_routing=" + json.dumps(interaction_decision.to_dict(), ensure_ascii=False)})
        if fast_decision is not None:
            msgs.append(
                {
                    "role": "system",
                    "content": "fast_path="
                    + json.dumps(
                        {
                            "handled": fast_decision.handled,
                            "kind": fast_decision.kind,
                            "immediate_reply": fast_decision.immediate_reply,
                            "overlay": fast_decision.overlay,
                            "run_slow": fast_decision.run_slow,
                        },
                        ensure_ascii=False,
                    ),
                }
            )
        msgs.append({"role": "system", "content": "state_context=" + json.dumps(state_context, ensure_ascii=False)})
        msgs.append({"role": "system", "content": "strategy_context=" + json.dumps(self._build_strategy_context(), ensure_ascii=False)})
        if getattr(self, "jev_router", None) is not None:
            domain = self.jev_router.domain
            msgs[0]["content"] = INTERACTION_PROMPT + (
                " This is the reply path; answer from provided observations without control tool calls."
                " Distinguish plan_accepted, action_executed and skill_feedback.target_reached."
                " For altitude progress always include measured actual altitude and the persistent target."
                " If estimating arrival from current VS, explicitly state that constant-speed assumption;"
                " during capture/deceleration do not claim a precise arrival time."
            ) + (
                " Respond in English." if lang == "en" else " Respond in Chinese.")
            msgs.append({"role": "system", "content": "environment_context=" + json.dumps({
                "name": domain.name, "description": domain.description}, ensure_ascii=False)})
        msgs.extend(ExternalAgentChatApp._domain_knowledge_messages(self, "dialogue"))
        msgs.extend(interaction_decision.history if interaction_decision is not None else self.state.history[-20:])
        msgs.append({"role": "user", "content": user_prompt})

        self._log_terminal(
            "[state_context] "
            + json.dumps(
                {
                    "phase": state_context.get("phase"),
                    "confidence": state_context.get("confidence"),
                    "evidence": state_context.get("evidence"),
                    "risks": state_context.get("risks"),
                    "workflow": state_context.get("workflow"),
                    "summary": state_context.get("summary"),
                    "navigation": compact_navigation_status(
                        state_context.get("navigation") or {}
                    ),
                    "error": state_context.get("error"),
                },
                ensure_ascii=False,
            )
        )
        return msgs

    def _build_sop_prompt_section(self) -> str:
        summary = self.sop_policy.prompt_summary()
        if not summary:
            return ""
        return summary + "\n"

    def _rewrite_tool_call_by_intent(self, user_prompt: str, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
        if getattr(self, "jev_router", None) is not None:
            return name, args, None
        text = (user_prompt or "").strip().lower()
        target_pitch = self.fast_router._parse_target_pitch_deg(text)
        target_heading = self.fast_router._parse_target_heading_deg(text)
        relative_heading_delta = self.fast_router._parse_relative_heading_delta_deg(text)
        if target_heading is None and relative_heading_delta is not None:
            target_heading = self.fast_router._target_heading_from_relative_delta(relative_heading_delta)

        if name == "set_pitch_cmd" and target_pitch is not None:
            return "set_target_pitch_deg", {"value": float(target_pitch)}, "raw pitch input rewritten to target pitch tool"
        if name in {"set_roll_cmd", "set_rudder_cmd"} and target_heading is not None:
            return "turn_to_heading", {"heading_deg": float(target_heading)}, "raw heading input rewritten to target heading tool"
        return name, args, None

    @staticmethod
    def _format_state_result_en(result: dict[str, Any]) -> str:
        state = result.get("state") or {}
        latest = state.get("latest") or {}
        risks = state.get("risks") or []
        risk_text = "no obvious risk" if not risks else "; ".join(map(str, risks))
        return (
            f"Phase: {state.get('phase', 'unknown')} | Confidence: {float(state.get('confidence') or 0.0):.2f} | "
            f"Airspeed: {ExternalAgentChatApp._format_spoken_number(latest.get('airspeed_kts'), decimals=0)} kt | "
            f"Altitude: {ExternalAgentChatApp._format_spoken_number(latest.get('altitude_ft'), decimals=0)} ft | "
            f"Vertical speed: {ExternalAgentChatApp._format_spoken_number(latest.get('vertical_speed_fpm'), decimals=0)} fpm | "
            f"Risks: {risk_text}"
        )

    @staticmethod
    def _format_fast_target_result_en(tool_result: dict[str, Any] | None) -> str:
        if not isinstance(tool_result, dict):
            return ""
        results = tool_result.get("results")
        if not isinstance(results, list):
            return ""
        parts: list[str] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool") or "")
            result = item.get("result") if isinstance(item.get("result"), dict) else {}
            ok = bool(result.get("ok"))
            if tool == "turn_to_heading":
                target = ExternalAgentChatApp._format_spoken_number(result.get("target_heading_deg"), decimals=0)
                current = ExternalAgentChatApp._format_spoken_number(result.get("final_heading_deg"), decimals=0)
                if ok:
                    parts.append(f"Heading target reached (target {target} degrees, current {current} degrees)")
                else:
                    parts.append(f"Heading target did not converge in time (target {target} degrees, current {current} degrees)")
            elif tool == "set_target_pitch_deg":
                target = ExternalAgentChatApp._format_spoken_number(result.get("target_pitch_deg"), decimals=2)
                current = ExternalAgentChatApp._format_spoken_number(result.get("final_pitch_deg"), decimals=2)
                if ok:
                    parts.append(f"Pitch target reached (target {target} degrees, current {current} degrees)")
                else:
                    parts.append(f"Pitch target did not converge in time (target {target} degrees, current {current} degrees)")
        return "; ".join(parts) + "." if parts else ""

    @staticmethod
    def _format_fast_control_result_en(tool_result: dict[str, Any] | None) -> str:
        if not isinstance(tool_result, dict):
            return ""
        executed = tool_result.get("executed") or []
        if not executed:
            return ""
        return "Executed: " + "; ".join(map(str, executed)) + "."

    def _analyze_user_utterance(self, text: str) -> UtteranceAnalysis:
        """Build the shared semantic view used by routing and authorization."""
        has_active_task = False
        tools = getattr(self, "tools", None)
        runtime = getattr(tools, "control_runtime", None)
        current_task = getattr(runtime, "current_task", None)
        if callable(current_task):
            has_active_task = current_task() is not None
        elif callable(getattr(tools, "control_status", None)):
            has_active_task = bool(tools.control_status().get("task") or {})

        policy = getattr(self, "fast_policy", None)
        state_query_terms = getattr(policy, "state_query_keywords", ())
        return analyze_utterance(
            text,
            has_active_task=has_active_task,
            additional_state_query_terms=state_query_terms,
        )

    def _fallback_semantic_route(self, prompt, context, failed):
        """One small independent semantic decision; never generate a control plan here."""
        domain = failed.domain or XPLANE_DOMAIN
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": ROUTE_INSTRUCTIONS +
                       " Return only JSON with route, task_update, state_fields, context_groups."
                       " Use only the supplied categories and field names. Do not generate a plan or reply."},
                      {"role": "user", "content": json.dumps({
                          "utterance": prompt, "dialogue": list(failed.history),
                          "context": compact_model_context(context), "routes": ROUTES,
                          "task_updates": TASK_UPDATES, "state_fields": domain.readout_fields,
                          "context_groups": list(domain.context_groups)}, ensure_ascii=False)}],
            response_format={"type": "json_object"}, temperature=0.0,
            max_tokens=getattr(self, "_chat_max_tokens", 400),
            timeout=getattr(self, "_chat_timeout_s", 6.0), **self._model_request_overrides())
        choice = response.choices[0]
        if choice.finish_reason == "length" or getattr(choice.message, "tool_calls", None):
            raise ValueError("semantic route incomplete or returned tools")
        route = parse_tool_arguments_object(choice.message.content)
        if (set(route) != {"route", "task_update", "state_fields", "context_groups"}
                or route.get("route") not in ROUTES or route.get("task_update") not in TASK_UPDATES):
            raise ValueError("invalid semantic route")
        for name, allowed in (("state_fields", domain.readout_fields), ("context_groups", domain.context_groups)):
            if not isinstance(route[name], list) or any(not isinstance(v, str) or v not in allowed for v in route[name]):
                raise ValueError("invalid semantic route fields")
        if route["route"] == "state_readout" and not route["state_fields"]:
            raise ValueError("semantic readout missing requested fields")
        if route["route"] not in {"control_task", "task_feedback", "supervise", "handover_and_supervise"}:
            route["task_update"] = "none"
        decision = JevRoutingDecision(route["route"], tuple(route["state_fields"]), tuple(route["context_groups"]),
            failed.history, source="llm_semantic_route", task_update=route["task_update"], domain=domain)
        self._log_terminal("[llm_semantic_route] " + json.dumps(decision.to_dict(), ensure_ascii=False))
        return decision

    def _run_fast_then_slow_turn(self, user_prompt: str, source: str = "voice_input", request_id=None) -> None:
        t0 = time.perf_counter()
        submitted_at = time.time()
        route_done = None
        interaction_decision = None
        fast_decision: FastPathDecision | None = None
        try:
            self.fast_inflight = True
            self.voice.transition(VoiceEventType.TURN_END, {"source": source})
            interaction_decision = None
            if getattr(self, "jev_router", None) is not None:
                context = self._build_state_context()
                request = ExternalAgentChatApp._new_user_request(self, user_prompt, context=context, request_id=request_id)
                request_id = request["request_id"]
                interaction_decision = self.jev_router.route(user_prompt, context, self.state.history)
                self._log_terminal("[jev_route] " + json.dumps(interaction_decision.to_dict(), ensure_ascii=False))
                if interaction_decision.source == "llm_fallback":
                    try:
                        interaction_decision = ExternalAgentChatApp._fallback_semantic_route(
                            self, user_prompt, context, interaction_decision)
                    except Exception as exc:
                        self._log_terminal("[semantic_route_failed] " + json.dumps({
                            "request_id": request_id, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
                        reply = ("The new request was not processed; the current task is unchanged."
                                 if self._current_voice_lang() == "en" else "新请求未处理，当前任务保持不变。")
                        fast_decision = FastPathDecision(True, "semantic_route_failed", reply, reply)
                route_done = time.perf_counter()
                task = (context.get("control") or {}).get("task") or {}
                analysis = interaction_decision.analysis(user_prompt, active_task=bool(task) and bool(task.get("valid", True)))
                if fast_decision is None and interaction_decision.route in {"supervise", "handover_and_supervise", "end_supervision"}:
                    fast_decision = self._handle_supervision(interaction_decision, user_prompt)
                if fast_decision is None:
                    fast_decision = dispatch_xplane_interaction(interaction_decision, self.tools, user_prompt, lang=self._current_voice_lang())
            else:
                analysis = ExternalAgentChatApp._analyze_user_utterance(self, user_prompt)
                fast_decision = self.fast_router.route(user_prompt, lang=self._current_voice_lang(), analysis=analysis)
            if fast_decision is not None:
                show_now = self._show_backend_agent_reply or (source == "voice_input" and self._show_backend_reply_for_voice_tasks)
                if show_now:
                    role = "Backend" if source == "voice_input" else "Agent"
                    self.root.after(0, lambda role=role: self._append_chat(role, fast_decision.immediate_reply))
                status_text = fast_decision.overlay
                if source == "voice_input":
                    status_text = f"[voice->backend] {fast_decision.overlay}"
                self.root.after(0, lambda: self._set_status(status_text))
                try:
                    self._send_overlay_to_plugin(fast_decision.overlay)
                except Exception as exc:
                    self._log_terminal(f"[fast_overlay_error] {type(exc).__name__}: {exc}")
                if fast_decision.tool_result is not None:
                    self._log_terminal("[fast_path_result] " + json.dumps(fast_decision.tool_result, ensure_ascii=False))
            else:
                self.root.after(0, lambda: self._set_status("LLM reasoning..."))

            should_run_slow = fast_decision is None or fast_decision.run_slow
            if should_run_slow:
                tool_name = ExternalAgentChatApp._control_tool_name(self)
                deferred_to = (
                    None
                    if fast_decision is None or not isinstance(fast_decision.tool_result, dict)
                    else fast_decision.tool_result.get("deferred_to")
                )
                control_deferred = fast_decision is not None and (
                    fast_decision.kind == "control_sequence_defer"
                    or deferred_to == tool_name
                )
                force_control_plan = analysis.requests_control and (
                    fast_decision is None
                    or control_deferred
                )
                if (source == "voice_input" and force_control_plan
                        and ExternalAgentChatApp._control_backend_name(self) != "jev_control"):
                    backend = ExternalAgentChatApp._control_backend_name(self)
                    if self._current_voice_lang() == "en":
                        acknowledgement = {
                            "reactive_policy": "Roger. Generating a feedback control policy.",
                            "timed_code": "Roger. Generating a timed control program.",
                            "sequence": "Roger. Generating the rolling control plan.",
                        }[backend]
                    else:
                        acknowledgement = {
                            "reactive_policy": "收到，正在生成反馈控制策略。",
                            "timed_code": "收到，正在生成定时控制程序。",
                            "sequence": "收到，正在生成滚动控制计划。",
                        }[backend]
                    self.root.after(0, lambda text=acknowledgement: self._speak_backend_result(text))
                self.voice.transition(VoiceEventType.AGENT_THINKING, {"source": "slow_path"})
                self._run_slow_turn(
                    user_prompt,
                    fast_decision,
                    source=source,
                    force_control_plan=force_control_plan,
                    utterance_analysis=analysis,
                    interaction_decision=interaction_decision,
                    request_id=request_id,
                )
            else:
                self.last_llm_ok_at = time.time()
                self.last_llm_latency_ms = int((time.perf_counter() - t0) * 1000)
                if interaction_decision is not None and fast_decision is not None:
                    self.state.append("assistant", fast_decision.immediate_reply)
                    self.communication.record_reply(fast_decision.immediate_reply)
                self.voice.transition(VoiceEventType.AGENT_SPEAKING, {"source": "fast_path"})
                if source == "voice_input" and fast_decision is not None:
                    self.root.after(0, lambda text=fast_decision.immediate_reply: self._speak_backend_result(text))
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            self._log_terminal(f"[fast/slow error] {err}\n{tb}")
            self.last_llm_error = err
            if self._show_backend_agent_reply:
                self.root.after(0, lambda: self._append_chat("Agent", "Processing failed. Please try again later." if self._current_ui_lang() == "en" else "处理失败，请稍后重试。"))
            self.root.after(0, lambda: self._set_status("Failed"))
            self.voice.transition(VoiceEventType.SILENCE_TIMEOUT, {"reason": "error"})
        finally:
            self._log_terminal("[interaction_timing] " + json.dumps({
                "event": "backend_turn_finished", "started_at_s": submitted_at,
                "source": source, "prompt": user_prompt,
                "request_id": request_id,
                "route": interaction_decision.route if interaction_decision else None,
                "route_ms": round((route_done - t0) * 1000, 1) if route_done is not None else None,
                "backend_total_ms": round((time.perf_counter() - t0) * 1000, 1),
            }, ensure_ascii=False))
            self.fast_inflight = False
            self.root.after(0, self._drain_pending_voice_prompt)

    def _run_slow_turn(
        self,
        user_prompt: str,
        fast_decision: FastPathDecision | None = None,
        *,
        source: str = "voice_input",
        force_control_plan: bool = False,
        utterance_analysis: UtteranceAnalysis | None = None,
        interaction_decision: JevRoutingDecision | None = None,
        request_id=None,
    ) -> None:
        t0 = time.perf_counter()
        try:
            self.llm_inflight = True
            if force_control_plan:
                reply, overlay, tool_events, async_jobs = self._run_initial_control_planner(
                    user_prompt, interaction_decision=interaction_decision, request_id=request_id)
            else:
                reply, overlay, tool_events, async_jobs = self._run_llm_with_tools(
                    user_prompt,
                    fast_decision=fast_decision,
                    utterance_analysis=utterance_analysis,
                    interaction_decision=interaction_decision,
                )
            bg_updates = self._drain_bg_summaries()
            final_reply = reply
            if async_jobs:
                running_text = ", ".join(async_jobs[:3])
                if self._current_voice_lang() == "en":
                    final_reply += f"\nStill running in the background: {running_text}."
                else:
                    final_reply += f"\n已在后台持续执行：{running_text}。"
            if bg_updates:
                label = "Backend result brief: " if self._current_voice_lang() == "en" else "后台结果简报："
                final_reply += "\n" + label + " ".join(bg_updates[:2])

            self.state.append("assistant", final_reply)
            self.communication.record_reply(final_reply)
            self._send_overlay_to_plugin(overlay)
            self.last_llm_ok_at = time.time()
            self.last_llm_error = None
            self.last_llm_latency_ms = int((time.perf_counter() - t0) * 1000)

            if tool_events:
                self._log_terminal("[tool_events] " + " | ".join(tool_events))
            show_final = self._show_backend_agent_reply or (source == "voice_input" and self._show_backend_reply_for_voice_tasks)
            if show_final:
                role = "Backend" if source == "voice_input" else "Agent"
                self.root.after(0, lambda role=role: self._append_chat(role, final_reply))
            self.root.after(0, lambda: self._set_status(f"Plugin summary sent: {overlay}"))
            self.voice.transition(VoiceEventType.AGENT_SPEAKING, {"source": "slow_path"})
            if source == "voice_input":
                self.root.after(0, lambda text=final_reply: self._speak_backend_result(text))
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            self._log_terminal(f"[LLM error] {err}\n{tb}")
            self.last_llm_error = err
            if self._show_backend_agent_reply:
                self.root.after(0, lambda: self._append_chat("Agent", "Model response failed. Please try again." if self._current_ui_lang() == "en" else "模型响应失败，请重试。"))
            self.root.after(0, lambda: self._set_status("Failed"))
            self.voice.transition(VoiceEventType.SILENCE_TIMEOUT, {"reason": "slow_path_error"})
        finally:
            self.llm_inflight = False

    def _run_llm_with_tools(
        self,
        user_prompt: str,
        *,
        fast_decision: FastPathDecision | None = None,
        utterance_analysis: UtteranceAnalysis | None = None,
        interaction_decision: JevRoutingDecision | None = None,
    ) -> tuple[str, str, list[str], list[str]]:
        messages = self._build_messages(user_prompt, fast_decision=fast_decision, interaction_decision=interaction_decision)
        tool_events: list[str] = []
        async_jobs: list[str] = []
        dedup_cache: dict[str, dict[str, Any]] = {}
        any_tool_succeeded = False
        reply_repair_attempted = False

        # 状态已在 prompt 中，最多允许三轮，避免模型用重复工具调用拖长座舱响应。
        for _ in range(3):
            tool_options = ({} if interaction_decision is not None else {
                "tools": ExternalAgentChatApp._tool_schemas_for_backend(self), "tool_choice": "auto"})
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                **tool_options,
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=getattr(self, "_chat_max_tokens", 400),
                timeout=getattr(self, "_chat_timeout_s", 6.0),
                **self._model_request_overrides(),
            )
            choice = response.choices[0]
            msg = choice.message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", "") or ""
            if reasoning:
                self._log_terminal(f"[llm_reasoning_suppressed] chars={len(reasoning)}")
            tool_calls = msg.tool_calls or []
            if tool_calls and interaction_decision is not None:
                raise RuntimeError("reply path returned an unauthorized tool call")

            if not tool_calls:
                finish_reason = getattr(choice, "finish_reason", None)
                self._log_terminal(
                    f"[LLM final] finish_reason={finish_reason} content_chars={len(content)} reasoning_chars={len(reasoning)}"
                )
                parsed = None if finish_reason == "length" else _parse_strict_agent_payload(content)
                if parsed is not None:
                    reply, overlay = parsed
                    self._log_terminal("[llm_reply] " + json.dumps({"reply": reply, "overlay": overlay}, ensure_ascii=False))
                    return reply, overlay, tool_events, async_jobs
                self._log_terminal("[llm_response_rejected] " + json.dumps({
                    "reason": "truncated" if finish_reason == "length" else "invalid_reply_format",
                    "finish_reason": finish_reason, "content": content}, ensure_ascii=False))
                if interaction_decision is not None and not reply_repair_attempted:
                    reply_repair_attempted = True
                    self._log_terminal("[llm_reply_repair] retry=1 tools_disabled=true")
                    messages = messages + [{"role": "user", "content": (
                        "Your last response was empty, truncated or invalid JSON. Answer my preceding request "
                        "now with one COMPLETE JSON object: {\"reply\":\"nonempty answer\",\"overlay\":\"short text\"}. "
                        "Use at most two short sentences, in my configured language. No analysis or tool calls. "
                        "Describe only the observed execution status; this reply does not change the control plan."
                    )}]
                    continue
                if interaction_decision is not None:
                    fallback = ("The text reply failed; no new control plan was submitted by this reply."
                                if self._current_voice_lang() == "en" else "文字回复生成失败；这次回复没有提交新的控制计划。")
                elif finish_reason != "length":
                    fallback = ("The model returned an invalid reply format. Please try again."
                                if self._current_voice_lang() == "en" else "模型返回的回复格式不正确，请重试。")
                elif self._current_voice_lang() == "en":
                    if any_tool_succeeded:
                        fallback = "The requested operation was processed."
                    elif tool_events:
                        fallback = "The requested operation could not be completed because the tool output was invalid."
                    else:
                        fallback = "I could not produce a concise response in time."
                elif any_tool_succeeded:
                    fallback = "请求的操作已处理。"
                elif tool_events:
                    fallback = "工具输出无效，请求未能完成。"
                else:
                    fallback = "模型未能及时生成简洁答复。"
                return fallback, fallback[:90], tool_events, async_jobs

            control_tool_name = ExternalAgentChatApp._control_tool_name(self)
            if any(call.function.name == control_tool_name for call in tool_calls):
                if utterance_analysis is None:
                    utterance_analysis = (interaction_decision.analysis(user_prompt, active_task=False)
                                          if interaction_decision is not None else
                                          ExternalAgentChatApp._analyze_user_utterance(self, user_prompt))
                if utterance_analysis.requests_control:
                    self._log_terminal(
                        "[control_tool_reroute] "
                        + json.dumps(
                            {
                                "tool": control_tool_name,
                                "reason": "generic_loop_control_call",
                                "authorization": "deferred_until_candidate_validates",
                            },
                            ensure_ascii=False,
                        )
                    )
                    return ExternalAgentChatApp._run_initial_control_planner(self, user_prompt, interaction_decision=interaction_decision)
                self._log_terminal(
                    "[control_tool_rejected] "
                    + json.dumps(
                        {
                            "tool": control_tool_name,
                            "reason": "control_intent_not_authorized",
                            "acts": sorted(act.value for act in utterance_analysis.acts),
                        },
                        ensure_ascii=False,
                    )
                )

            assistant_tool_calls: list[dict[str, Any]] = []
            tool_results: list[tuple[str, dict[str, Any]]] = []
            for call in tool_calls:
                call_id = call.id
                name = call.function.name
                arg_text = call.function.arguments or "{}"
                argument_error = None
                try:
                    args = parse_tool_arguments_object(arg_text)
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    args = {}
                    argument_error = f"{type(exc).__name__}: {exc}"

                if argument_error is not None:
                    exec_name, exec_args, rewrite_note = name, {}, None
                    cache_key = ""
                    result = {
                        "ok": False,
                        "error": "invalid_tool_arguments_json",
                        "detail": argument_error,
                    }
                elif name == control_tool_name:
                    exec_name, exec_args, rewrite_note = name, args, None
                    cache_key = ""
                    result = {
                        "ok": False,
                        "error": "control_intent_not_authorized",
                    }
                else:
                    exec_name, exec_args, rewrite_note = self._rewrite_tool_call_by_intent(
                        user_prompt,
                        name,
                        args,
                    )
                    cache_key = ""
                    if exec_name in {"set_target_pitch_deg", "turn_to_heading"}:
                        cache_key = f"{exec_name}:{json.dumps(exec_args, sort_keys=True, ensure_ascii=False)}"
                    if cache_key and cache_key in dedup_cache:
                        result = dict(dedup_cache[cache_key])
                        result["deduped"] = True
                    else:
                        if exec_name in {"set_target_pitch_deg", "turn_to_heading"}:
                            result = self.tools.execute_async(exec_name, exec_args)
                        else:
                            result = self.tools.execute(exec_name, exec_args)
                        if cache_key:
                            dedup_cache[cache_key] = dict(result)

                if rewrite_note is not None:
                    result = {
                        **result,
                        "rewritten_from_tool": name,
                        "rewritten_to_tool": exec_name,
                        "rewritten_to_args": exec_args,
                    }
                if result.get("mode") == "async" and result.get("accepted"):
                    async_jobs.append(f"{exec_name}(job={result.get('job_id')})")
                ok = bool(result.get("ok"))
                any_tool_succeeded = any_tool_succeeded or ok
                label = f"{name}->{exec_name}" if exec_name != name else name
                tool_events.append(f"Tool {label}: {'OK' if ok else 'FAILED'}")
                if rewrite_note is not None:
                    self._log_terminal(f"[tool_rewrite] {rewrite_note}; from={name} args={args} to={exec_name} args={exec_args}")
                self._log_terminal(f"[tool] {label} args={exec_args if exec_name != name else args} result={result}")

                assistant_tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arg_text,
                        },
                    }
                )
                tool_results.append((call_id, result))

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": assistant_tool_calls,
            }
            if reasoning:
                assistant_message["reasoning_content"] = reasoning
            messages.append(assistant_message)
            for call_id, result in tool_results:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        if self._current_voice_lang() == "en":
            fallback = "The tool request did not complete after three bounded attempts."
        else:
            fallback = "工具请求在三次限定尝试后仍未完成。"
        return fallback, fallback[:90], tool_events, async_jobs

    @staticmethod
    def _truncate_utf8_safe(text: str, max_bytes: int) -> tuple[str, bool]:
        if max_bytes <= 0:
            return "", bool(text)
        encoded = text.encode("utf-8")
        if len(encoded) <= max_bytes:
            return text, False
        truncated = encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()
        return truncated, True

    def _send_overlay_to_plugin(self, overlay: str) -> None:
        msg = overlay.replace("\r", " ").replace("\n", " ").strip()
        payload, truncated = self._truncate_utf8_safe(msg, 1800 - len("AGENT|"))
        if truncated:
            self._log_terminal(f"[plugin_overlay_truncated] original_bytes={len(msg.encode('utf-8'))} max_bytes={1800 - len('AGENT|')}")
        wire = f"AGENT|{payload}"
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.sendto(wire.encode("utf-8"), (self.plugin_host, self.plugin_port))
            self.last_plugin_ok_at = time.time()
            self.last_plugin_error = None
        except Exception as exc:
            self.last_plugin_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            sock.close()

    def _schedule_health_refresh(self) -> None:
        self._refresh_health()
        self.root.after(1200, self._schedule_health_refresh)

    def _refresh_health(self) -> None:
        now = time.time()
        self._schedule_control_replan()

        latest = self.monitor.get_latest()
        xpc_err = self.monitor.get_last_error()
        if latest is not None:
            self._set_health_item("xpc", level="ok", text="XPC: Connected")
        elif xpc_err:
            self._set_health_item("xpc", level="err", text=f"XPC: {xpc_err}")
        else:
            self._set_health_item("xpc", level="warn", text="XPC: Waiting samples")

        if self.last_plugin_error:
            self._set_health_item("plugin", level="err", text=f"Plugin: {self.last_plugin_error}")
        elif self.last_plugin_ok_at is None:
            self._set_health_item("plugin", level="warn", text="Plugin: No message sent yet")
        else:
            age = int(now - self.last_plugin_ok_at)
            level = "ok" if age <= 20 else "warn"
            self._set_health_item("plugin", level=level, text=f"Plugin: Sent {age}s ago")

        if self.llm_inflight:
            self._set_health_item("llm", level="busy", text="LLM: Requesting")
        elif self.proactive_inflight:
            self._set_health_item("llm", level="busy", text="LLM: Proactive alerting")
        elif self.last_llm_error:
            self._set_health_item("llm", level="err", text=f"LLM: {self.last_llm_error}")
        elif self.last_llm_ok_at is not None:
            age = int(now - self.last_llm_ok_at)
            latency = f"{self.last_llm_latency_ms}ms" if self.last_llm_latency_ms is not None else "-"
            level = "ok" if age <= 60 else "warn"
            self._set_health_item("llm", level=level, text=f"LLM: OK {latency}, {age}s ago")
        else:
            self._set_health_item("llm", level="warn", text="LLM: Idle")

        voice_state = str(self.voice.snapshot().get("state") or "idle")
        if self.voice_config.enabled and self.voice_ui_running:
            self._set_health_item("voice_gateway", level="ok", text=f"Voice Gateway: {voice_state}")
        elif self.voice_config.enabled:
            self._set_health_item("voice_gateway", level="warn", text="Voice Gateway: Stopped")
        else:
            self._set_health_item("voice_gateway", level="warn", text="Voice Gateway: Disabled")

        backend_busy = self.fast_inflight or self.llm_inflight
        self._set_health_item(
            "backend",
            level="busy" if backend_busy else "ok",
            text="Backend Running: Yes" if backend_busy else "Backend Running: Idle",
        )
        tts_active = voice_state == "agent_speaking"
        self._set_health_item(
            "tts",
            level="busy" if tts_active else "ok",
            text="TTS Playback: Active" if tts_active else "TTS Playback: Idle",
        )

        base_status = self.status_var.get()
        for marker in (" | Voice Gateway:", " | Strategy:", " | Control:"):
            base_status = base_status.split(marker, 1)[0]
        if self.fast_inflight:
            base_status = "Fast path running..."
        control = self.tools.control_status()
        backend = str(control.get("backend") or ExternalAgentChatApp._control_backend_name(self))
        label = f"{backend}/{control.get('low_level', 'direct')}" if backend == "jev_control" else backend
        control_suffix = f" | Control: {label}/{control['runtime_mode']}/{control['authority']}"
        if backend == "jev_control":
            decision = control.get("last_decision") or {}
            tactic = control.get("current_tactic") or {}
            control_suffix += f"/{control.get('reason', '')}"
            if tactic:
                control_suffix += f" intent={tactic['id']}"
            if decision:
                control_suffix += f" {decision.get('choice')} {decision.get('latency_ms')}ms"
        if self.voice_config.enabled:
            strategy = self._build_strategy_context()
            self.status_var.set(
                f"{base_status} | Voice Gateway: {voice_state}"
                + f" | Strategy: v{strategy['version']}"
                + control_suffix
            )
            self._sync_voice_transcript_to_chat()
        else:
            self.status_var.set(base_status + control_suffix)

    def run(self) -> None:
        key = self.voice_ptt_key_var.get().strip().upper() or "F12"
        self._append_chat("Agent", self._voice_text("ready_message").format(key=key))
        if self.voice_config.enabled:
            self.voice_ui_running = self.voice_session is not None
            if self.voice_ui_running:
                self.voice_button.configure(text=self._voice_text("voice_stop"))
            else:
                self.voice_button.configure(text=self._voice_text("voice_start"))
        if self.partner_observer is not None:
            self.partner_observer.start()
        self.root.mainloop()

    def _on_close(self) -> None:
        try:
            if self.partner_observer is not None:
                self.partner_observer.stop()
            self._stop_background.set()
            self._stop_strategy.set()
            if self.voice_session is not None:
                self.voice_session.stop()
            self.proactive_watchdog.stop()
            self.tools.stop()
            if self.jev_router is not None:
                self.jev_router.close()
            self.monitor.stop()
            close_executor = getattr(self.executor, "close", None)
            if callable(close_executor):
                close_executor()
        finally:
            self.root.destroy()

    def _run_strategy_worker(self) -> None:
        interval_ms = 1500
        while not self._stop_strategy.is_set():
            try:
                if not hasattr(self, "root") or self.root is None:
                    time.sleep(0.5)
                    continue
                state_context = self._build_state_context()
                delta = {
                    "language": "zh",
                    "phase": state_context.get("phase"),
                    "risk_level": "high" if state_context.get("risks") else "normal",
                    "style": "concise_operational",
                    "policy": "voice_no_autonomous_action",
                }
                with self._strategy_lock:
                    if delta != self._strategy_delta:
                        self._strategy_delta = delta
                        self._strategy_version += 1
                        self._strategy_updated_at = time.time()
                self.root.after(0, lambda workflow=state_context.get("workflow"): self._update_workflow_bar(workflow))
            except Exception as exc:
                self._log_terminal(f"[strategy_worker] {type(exc).__name__}: {exc}")
            self._stop_strategy.wait(interval_ms / 1000.0)

    def _drain_pending_voice_prompt(self) -> None:
        if self.fast_inflight or self.llm_inflight:
            return
        try:
            prompt = self._pending_voice_prompts.get_nowait()
        except queue.Empty:
            return
        self._log_terminal(f"[voice_auto_submit] drain queued prompt: {prompt}")
        self._submit_user_prompt(prompt, source="voice_input")

    def _sync_voice_transcript_to_chat(self) -> None:
        snap = self.voice.snapshot()
        partial = str(snap.get("last_partial_text") or "").strip()
        final = str(snap.get("last_final_text") or "").strip()
        partial_role = str(snap.get("last_partial_role") or "").strip().lower()
        final_role = str(snap.get("last_final_role") or "").strip().lower()
        if partial and partial != self._voice_partial_rendered:
            self._voice_partial_rendered = partial
            if partial_role == "agent":
                self._voice_agent_partial_last = partial
                self._voice_agent_partial_buffer = partial
                self._set_status(f"TTS Playback: {partial[:60]}")
            else:
                self._voice_pilot_partial_last = partial
                self._set_status(f"Listening: {partial[:60]}")
                if self._should_emit_partial(self._voice_pilot_partial_last_emit, partial):
                    self._voice_pilot_partial_last_emit = partial
                    self._append_chat("Pilot [voice]", f"[voice~] {partial}")
        if final and (final != self._voice_final_seen or final_role != self._voice_final_seen_role):
            self._voice_final_seen = final
            self._voice_final_seen_role = final_role
            if final_role != "agent":
                _log_dialogue("pilot", final, source="voice_asr")
            if final_role == "agent":
                if self._is_meaningful_agent_voice_text(final):
                    self._log_terminal(f"[voice_tts_transcript] {final}")
                    self._voice_agent_partial_flushed = final
                    self._voice_agent_partial_buffer = ""
            else:
                submitted = self._maybe_submit_voice_final(final)
                if not submitted:
                    self._append_chat("Pilot [voice]", f"[voice] {final}")
        self._update_voice_text_capability_hint()
        self._flush_agent_voice_buffer_if_needed()

    def _submit_user_prompt(self, prompt: str, *, source: str) -> None:
        clean = (prompt or "").strip()
        if not clean:
            return
        request = ExternalAgentChatApp._new_user_request(self, clean)
        self._log_terminal("[user_input] " + json.dumps({"source": source, "text": clean}, ensure_ascii=False))
        self.voice.transition(VoiceEventType.USER_SPEAKING, {"source": source})
        self._append_chat("Pilot [voice]", clean)
        self.state.append("user", clean)
        if source == "voice_input":
            self._set_status(self._voice_text("voice_backend_processing"))
            self._log_terminal(f"[voice_backend_dispatch] {clean}")
        else:
            self._set_status(self._voice_text("processing"))
        threading.Thread(target=self._run_fast_then_slow_turn,
                         args=(clean, source, request["request_id"]), daemon=True).start()

    def _maybe_submit_voice_final(self, final_text: str) -> bool:
        """Dispatch one pilot ASR final to backend or gateway speech."""
        if not self._voice_auto_submit_enabled:
            return False
        text = (final_text or "").strip()
        if not text:
            return False
        if getattr(self, "jev_router", None) is None:
            decision = self._classify_voice_final(text)
            self._log_terminal("[voice_intent] " + json.dumps(asdict(decision), ensure_ascii=False))
            if decision.intent in {"smalltalk", "unclear"}:
                self._allow_gateway_tts(True, ttl_s=10.0)
                self._log_terminal(f"[voice_auto_submit] keep in voice gateway: {text}")
                return False
        # Jev routing happens once in the backend worker, never on the Tk UI thread.
        self._allow_gateway_tts(False, ttl_s=0.5)
        if text == self._voice_pilot_final_last_handled:
            return False
        if self.fast_inflight or self.llm_inflight:
            try:
                self._pending_voice_prompts.put_nowait(text)
                self._log_terminal(f"[voice_auto_submit] queued while busy: {text}")
                self._voice_pilot_final_last_handled = text
                return True
            except queue.Full:
                self._log_terminal(f"[voice_auto_submit] queue full, dropped: {text}")
                return False
        self._voice_pilot_final_last_handled = text
        self._log_terminal(f"[voice_auto_submit] submit: {text}")
        self._submit_user_prompt(text, source="voice_input")
        return True

    def _classify_voice_final(self, text: str) -> VoiceIntentDecision:
        """Classify ASR final with deterministic rules first and optional LLM fallback."""
        rule_decision = self._classify_voice_final_by_rule(text)
        if (
            self._voice_intent_llm_fallback
            and rule_decision.confidence < self._voice_intent_llm_threshold
            and self.client is not None
        ):
            llm_decision = self._classify_voice_final_by_llm(text)
            if llm_decision is not None:
                if llm_decision.intent == "flight_task" or llm_decision.confidence >= self._voice_intent_llm_threshold:
                    return llm_decision
        return rule_decision

    def _classify_voice_final_by_rule(self, text: str) -> VoiceIntentDecision:
        t = (text or "").strip().lower()
        if not t:
            return VoiceIntentDecision("unclear", 1.0, "empty_text")
        if self._voice_agent_call_mode == "always":
            return VoiceIntentDecision("flight_task", 1.0, "VOICE_AGENT_CALL_MODE=always")
        if self._voice_agent_call_mode == "never":
            return VoiceIntentDecision("smalltalk", 1.0, "VOICE_AGENT_CALL_MODE=never")
        if self._should_dispatch_voice_to_backend(t):
            return VoiceIntentDecision("flight_task", 0.95, "flight_keyword")
        smalltalk_exact = {
            "你是谁",
            "你是什么",
            "你叫什么",
            "hello",
            "hi",
            "你好",
            "谢谢",
            "辛苦了",
        }
        if t in smalltalk_exact:
            return VoiceIntentDecision("smalltalk", 0.95, "smalltalk_exact")
        if len(t) <= 2:
            return VoiceIntentDecision("unclear", 0.85, "too_short")
        if any(token in t for token in ("飞机", "飞行", "x-plane", "xplane", "副驾", "驾驶", "机场", "跑道")):
            return VoiceIntentDecision("flight_task", 0.75, "aviation_context")
        if any(token in t for token in ("什么", "怎么", "能不能", "可以", "帮我", "请你")):
            return VoiceIntentDecision("unclear", 0.45, "ambiguous_request")
        return VoiceIntentDecision("smalltalk", 0.7, "default_non_flight")

    def _classify_voice_final_by_llm(self, text: str) -> VoiceIntentDecision | None:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Classify one ASR final utterance for an X-Plane voice gateway. "
                            "Return only JSON with intent, confidence, reason. "
                            "intent must be one of flight_task, smalltalk, unclear. "
                            "Use flight_task for aircraft state, control, risk, tool, navigation, flight operation, or simulator status. "
                            "Use unclear for incomplete commands or missing target/action. Prefer flight_task when safety-relevant."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.0,
                max_tokens=80,
                **self._model_request_overrides(),
            )
            content = response.choices[0].message.content or ""
            data = json.loads(content[content.find("{") : content.rfind("}") + 1])
            intent = str(data.get("intent") or "").strip()
            if intent not in {"flight_task", "smalltalk", "unclear"}:
                return None
            confidence = float(data.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))
            reason = str(data.get("reason") or "llm_classifier").strip()
            return VoiceIntentDecision(intent, confidence, reason, "llm")
        except Exception as exc:
            self._log_terminal(f"[voice_intent_llm] failed: {type(exc).__name__}: {exc}")
            return None

    def _should_dispatch_voice_to_backend(self, text: str) -> bool:
        t = (text or "").strip().lower()
        if not t:
            return False
        analysis = ExternalAgentChatApp._analyze_user_utterance(self, t)
        if analysis.is_flight_related:
            return True

        # These domain concepts are relevant to the co-pilot even when the
        # utterance is neither a telemetry query nor a control request.
        aviation_context_terms = (
            "飞机",
            "飞行",
            "副驾",
            "驾驶",
            "机场",
            "跑道",
            "失速",
            "超速",
            "风险",
            "告警",
            "自动驾驶",
            "x-plane",
            "xplane",
            "aircraft",
            "flight",
            "copilot",
            "airport",
            "runway",
            "stall",
            "overspeed",
            "autopilot",
        )
        return any(term in t for term in aviation_context_terms)

    def _allow_gateway_tts(self, allowed: bool, *, ttl_s: float) -> None:
        session = self.voice_session
        if session is None:
            return
        try:
            session.allow_gateway_tts(allowed, ttl_s=ttl_s)
        except Exception as exc:
            self._log_terminal(f"[voice_gateway_tts_policy] failed: {type(exc).__name__}: {exc}")

    def _speak_backend_result(self, text: str, *, verbatim: bool = False) -> None:
        """Convert backend result into pilot-friendly speech and send ChatTTSText."""
        playback_text = text.strip() if verbatim else self._build_voice_playback_text(text, lang=self._current_voice_lang())
        if not playback_text:
            return
        if playback_text != self._voice_playback_text_last:
            self._append_chat("Voice", f"[playback] {playback_text}")
            self._voice_playback_text_last = playback_text
        session = self.voice_session
        spoken = False
        if session is not None:
            try:
                spoken = bool(session.speak_text(playback_text))
            except Exception as exc:
                self._log_terminal(f"[voice_tts] ChatTTSText failed: {type(exc).__name__}: {exc}")
        if spoken:
            self._set_status(self._voice_text("tts_queued"))
        else:
            self._set_status(self._voice_text("tts_unavailable"))

    def _speak_proactive_result(self, text: str, started: float) -> None:
        if (getattr(self, "_voice_ptt_pressed", False)
                or getattr(self, "_last_voice_input_started", 0) > started
                or getattr(self, "fast_inflight", False) or getattr(self, "llm_inflight", False)):
            self._log_terminal("[proactive_suppressed] user_turn_has_priority")
            return
        self._speak_backend_result(text, verbatim=True)

    @staticmethod
    def _build_voice_playback_text(text: str, *, lang: str = "zh") -> str:
        """Sanitize backend text for speech without changing auditable Backend UI text."""
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if not clean:
            return ""
        clean = re.sub(r"\boverlay\s*[:：]\s*[^。！？.!?]*(?:[。！？.!?]|$)", "", clean, flags=re.IGNORECASE).strip()
        operational_prefixes = (
            "收到", "控制计划", "请求的操作", "模型未能", "roger", "control plan", "the requested operation",
        )
        if clean.lower().startswith(operational_prefixes):
            return ExternalAgentChatApp._trim_voice_text(clean, 140 if lang == "en" else 90, lang=lang)
        translated = ExternalAgentChatApp._translate_backend_voice_summary(clean, lang=lang)
        if translated:
            return translated
        running_text = "Backend control accepted and still running." if lang == "en" else "后台控制已接收，正在持续执行。"
        task_text = "background task" if lang == "en" else "后台任务"
        clean = re.sub(r"已在后台持续执行\s*[:：]\s*[^。！？.!?]*(?:[。！？.!?]|$)", running_text, clean).strip()
        clean = re.sub(r"\b[a-zA-Z_]+\s*\(job=[^)]+\)", task_text, clean)
        clean = re.sub(r"\bjob(?:_id)?\s*[:=]\s*[0-9a-fA-F-]+\b", "", clean)
        clean = re.sub(r"\bjob(?:_id)?\s*[:=]\s*[\w-]+\b", "", clean, flags=re.IGNORECASE)
        clean = ExternalAgentChatApp._round_long_numbers_for_voice(clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        state_summary = ExternalAgentChatApp._build_state_voice_summary(clean, lang=lang)
        if state_summary:
            return state_summary
        return ExternalAgentChatApp._build_general_voice_summary(clean, lang=lang)

    @staticmethod
    def _build_list_voice_summary(text: str, *, lang: str) -> str:
        items = [
            item.strip(" -:：;；,.，。")
            for item in re.findall(r"(?:^|\s)\d+\.\s*(.*?)(?=\s+\d+\.|$)", text)
            if item.strip(" -:：;；,.，。")
        ]
        if len(items) < 2:
            return ""
        compact_items = []
        for item in items[:4]:
            item = re.sub(r"\*\*", "", item)
            item = re.sub(r"\s+", " ", item).strip()
            sentence = ExternalAgentChatApp._split_voice_sentences(item)[0] if item else ""
            compact_items.append(ExternalAgentChatApp._trim_voice_text(sentence, 70, lang=lang))
        if lang == "en":
            joined = "; ".join(compact_items)
            suffix = f"; plus {len(items) - len(compact_items)} more." if len(items) > len(compact_items) else "."
            return f"Summary: {joined}{suffix}"
        joined = "；".join(compact_items)
        suffix = f"；另有 {len(items) - len(compact_items)} 项。" if len(items) > len(compact_items) else "。"
        return f"简要播报：{joined}{suffix}"

    @staticmethod
    def _build_general_voice_summary(text: str, *, lang: str) -> str:
        list_summary = ExternalAgentChatApp._build_list_voice_summary(text, lang=lang)
        if list_summary:
            return list_summary

        if lang == "en":
            english_match = re.search(r"\bEnglish\s*[:：]\s*(.+)$", text, flags=re.IGNORECASE)
            if english_match:
                text = english_match.group(1).strip()

        sentences = ExternalAgentChatApp._split_voice_sentences(text)
        if not sentences:
            return ""

        selected: list[str] = []
        for sentence in sentences:
            if re.fullmatch(r"\d+\.?", sentence.strip()):
                continue
            selected.append(ExternalAgentChatApp._trim_voice_text(sentence, 110, lang=lang))
            if len(selected) >= 2:
                break
        if not selected:
            selected = [ExternalAgentChatApp._trim_voice_text(text, 120, lang=lang)]

        joined = "; ".join(selected) if lang == "en" else "；".join(selected)
        max_len = 220 if lang == "en" else 160
        if len(joined) > max_len:
            joined = ExternalAgentChatApp._trim_voice_text(joined, max_len, lang=lang)
        if lang == "en":
            return f"Briefly: {joined}."
        return f"简要播报：{joined}。"

    @staticmethod
    def _split_voice_sentences(text: str) -> list[str]:
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if not clean:
            return []
        parts = re.findall(r".+?(?:[。！？!?]|(?<!\d)\.(?!\d)|$)", clean)
        return [part.strip(" -:：;；,.，。") for part in parts if part.strip(" -:：;；,.，。")]

    @staticmethod
    def _trim_voice_text(text: str, limit: int, *, lang: str) -> str:
        clean = re.sub(r"\s+", " ", (text or "").strip(" -:：;；,.，。"))
        if len(clean) <= limit:
            return clean
        if lang == "en":
            words = clean.split()
            out = ""
            for word in words:
                candidate = word if not out else out + " " + word
                if len(candidate) > max(limit - 3, 1):
                    break
                out = candidate
            return (out or clean[: max(limit - 3, 1)].rstrip()) + "..."
        return clean[: max(limit - 3, 1)].rstrip() + "..."

    @staticmethod
    def _translate_backend_voice_summary(text: str, *, lang: str) -> str:
        if lang != "en":
            return ""
        state_summary = ExternalAgentChatApp._build_state_voice_summary(text, lang="en")
        if state_summary:
            return state_summary

        heading = ExternalAgentChatApp._match_target_summary(text, label="航向目标", unit="degrees")
        if heading:
            target, current, reached = heading
            if reached:
                return f"Heading target reached: target {target} degrees, current heading about {current} degrees."
            return f"Heading target did not converge in time: target {target} degrees, current heading about {current} degrees."

        pitch = ExternalAgentChatApp._match_target_summary(text, label="俯仰目标", unit="degrees")
        if pitch is None:
            pitch = ExternalAgentChatApp._match_target_summary(text, label="仰角目标", unit="degrees")
        if pitch:
            target, current, reached = pitch
            if reached:
                return f"Pitch target reached: target {target} degrees, current pitch about {current} degrees."
            return f"Pitch target did not converge in time: target {target} degrees, current pitch about {current} degrees."

        if "状态读取失败" in text or "当前状态读取失败" in text:
            return "Flight state read failed."
        blocked = re.search(r"已阻止执行[:：]\s*([^。.!?]+)", text)
        if blocked:
            return f"Command blocked: {blocked.group(1).strip()}."
        return ""

    @staticmethod
    def _match_target_summary(text: str, *, label: str, unit: str) -> tuple[str, str, bool] | None:
        if label not in text:
            return None
        target_match = re.search(r"目标\s*([+-]?\d+(?:\.\d+)?)\s*°?", text)
        current_match = re.search(r"当前(?:约)?\s*([+-]?\d+(?:\.\d+)?)\s*°?", text)
        if not target_match or not current_match:
            return None
        target = ExternalAgentChatApp._format_spoken_number(target_match.group(1), decimals=0 if label == "航向目标" else 2)
        current = ExternalAgentChatApp._format_spoken_number(current_match.group(1), decimals=0 if label == "航向目标" else 2)
        reached = "已完成" in text or "已达到" in text
        return target, current, reached

    @staticmethod
    def _round_long_numbers_for_voice(text: str) -> str:
        def repl(match: re.Match[str]) -> str:
            raw = match.group(0)
            try:
                value = float(raw)
            except Exception:
                return raw
            return ExternalAgentChatApp._format_spoken_number(value, decimals=2)

        return re.sub(r"-?\d+\.\d+", repl, text)

    @staticmethod
    def _format_spoken_number(value: Any, *, decimals: int = 2) -> str:
        if value is None:
            return "-"
        try:
            number = float(value)
        except Exception:
            return str(value)
        if decimals <= 0:
            return str(int(round(number)))
        text = f"{number:.{decimals}f}"
        return text.rstrip("0").rstrip(".")

    @staticmethod
    def _build_state_voice_summary(text: str, *, lang: str = "zh") -> str:
        if "阶段" not in text or "空速" not in text or "高度" not in text:
            return ""
        phase = ExternalAgentChatApp._extract_labeled_value(text, "阶段")
        speed = ExternalAgentChatApp._extract_labeled_number(text, "空速")
        altitude = ExternalAgentChatApp._extract_labeled_number(text, "高度")
        risk = ExternalAgentChatApp._extract_labeled_value(text, "风险")
        parts: list[str] = []
        if phase:
            if lang == "en":
                parts.append(f"currently {ExternalAgentChatApp._voice_phase_label(phase, lang=lang)}")
            else:
                parts.append(f"当前{ExternalAgentChatApp._voice_phase_label(phase, lang=lang)}")
        if speed is not None:
            parts.append(f"airspeed about {speed:.0f} knots" if lang == "en" else f"空速约{speed:.0f}节")
        if altitude is not None:
            parts.append(f"altitude about {altitude:.0f} feet" if lang == "en" else f"高度约{altitude:.0f}英尺")
        if risk:
            if "无" in risk and "风险" in risk:
                parts.append("no obvious risk detected" if lang == "en" else "未见明显风险")
            else:
                parts.append(f"risk note: {risk}" if lang == "en" else f"风险提示：{risk}")
        if not parts:
            return ""
        return (", ".join(parts) + ".") if lang == "en" else ("，".join(parts) + "。")

    @staticmethod
    def _extract_labeled_value(text: str, label: str) -> str:
        match = re.search(rf"{re.escape(label)}\s*[:：]\s*([^|，。,;；]+)", text)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_labeled_number(text: str, label: str) -> float | None:
        match = re.search(rf"{re.escape(label)}\s*[:：]\s*(-?\d+(?:\.\d+)?)", text)
        if not match:
            return None
        try:
            return float(match.group(1))
        except Exception:
            return None

    @staticmethod
    def _voice_phase_label(phase: str, *, lang: str = "zh") -> str:
        phase = phase.strip()
        if lang == "en":
            labels = {
                "cruise": "in cruise",
                "takeoff_roll": "in takeoff roll",
                "climb": "in climb",
                "approach": "on approach",
                "landing_roll": "in landing roll",
                "ground_hold": "holding on the ground",
            }
            return labels.get(phase, f"in phase {phase}")
        labels = {
            "cruise": "处于巡航阶段",
            "takeoff_roll": "处于起飞滑跑阶段",
            "climb": "处于爬升阶段",
            "approach": "处于进近阶段",
            "landing_roll": "处于着陆滑跑阶段",
            "ground_hold": "在地面等待",
        }
        return labels.get(phase, f"阶段为{phase}")

    @staticmethod
    def _should_emit_partial(last: str, current: str) -> bool:
        if not current:
            return False
        if not last:
            return len(current) >= 6
        if current == last:
            return False
        if len(current) - len(last) >= 8:
            return True
        if current.endswith(("。", "！", "？", ".", "!", "?")):
            return True
        return False

    def _flush_agent_voice_buffer_if_needed(self) -> None:
        # If server does not provide explicit agent final text, keep one readable
        # transcript line in UI for post-hoc review when speech segment ends.
        if not self._voice_agent_partial_buffer:
            return
        state = str(self.voice.snapshot().get("state") or "")
        if state == "agent_speaking":
            return
        text = self._voice_agent_partial_buffer.strip()
        if not text:
            return
        if not self._is_meaningful_agent_voice_text(text):
            self._voice_agent_partial_buffer = ""
            return
        if text == self._voice_agent_partial_flushed:
            self._voice_agent_partial_buffer = ""
            return
        self._voice_agent_partial_flushed = text
        self._voice_agent_partial_buffer = ""
        self._log_terminal(f"[voice_tts_transcript_flush] {text}")

    def _update_voice_text_capability_hint(self) -> None:
        # If model keeps speaking but transcript remains tiny/noisy, show explicit hint.
        snap = self.voice.snapshot()
        state = str(snap.get("state") or "")
        if state != "agent_speaking":
            return
        text = str(snap.get("last_partial_text") or "").strip()
        if len(text) <= 1:
            if self._voice_transcript_from_model_capable:
                self._voice_transcript_from_model_capable = False
                self._set_status("Agent speaking (audio-only or weak text stream)")
        else:
            self._voice_transcript_from_model_capable = True

    @staticmethod
    def _is_meaningful_agent_voice_text(text: str) -> bool:
        t = (text or "").strip()
        if len(t) < 2:
            return False
        if t in {"。", "，", ".", ",", "嗯", "啊"}:
            return False
        zh_count = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
        an_count = sum(1 for ch in t if ch.isalnum())
        return zh_count >= 1 or an_count >= 2


def main() -> int:
    load_env_files()
    log_dir = Path(os.getenv("COPILOT_AGENT_LOG_DIR", "logs/agent"))
    if not log_dir.is_absolute():
        log_dir = Path(__file__).resolve().parent / log_dir
    with AgentRunLog(log_dir):
        print("[run_config] " + json.dumps({key: os.getenv(key) for key in (
            "OPENAI_MODEL", "COPILOT_CONTROL_BACKEND", "COPILOT_CONTROL_MODE",
            "COPILOT_INTERACTION_ROUTER", "JEV_MODEL", "JEV_DECISION_HZ",
            "JEV_TIMEOUT_S", "JEV_MAX_HOLD_S", "JEV_MAX_STATE_AGE_S", "JEV_CONTROL_STEPS",
            "JEV_LOW_LEVEL", "JEV_AP_AUTOTHROTTLE", "JEV_AP_VS_OPTIONS_FPM",
            "JEV_C172_ROTATE_KTS", "JEV_C172_CLIMB_KTS", "JEV_C172_HANDOFF_AGL_FT",
            "COPILOT_PLANNING_AIRCRAFT",
        )}), flush=True)
        app = ExternalAgentChatApp()
        app.run()
    return 0


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_env_files() -> None:
    here = Path(__file__).resolve().parent
    candidates = [
        here / ".env",
        here / "xplane_agent_chat_plugin" / ".env",
    ]
    for path in candidates:
        _load_dotenv(path)



if __name__ == "__main__":
    raise SystemExit(main())
