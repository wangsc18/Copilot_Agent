"""数据采集模块（Co-Pilot 推理后端微调用）。

按 docs/CO_PILOT_FINETUNE_STRATEGY.md §6 采集真实学员飞行数据，供 SFT / RM / DPO 使用。

默认关闭；设环境变量 DATA_COLLECTION=1 启用，数据写入 data_collection/sessions/<session_id>/。
可选环境变量：
  DATA_COLLECTION_DIR  自定义输出根目录（默认 <项目根>/data_collection）
  MISSION_BRIEF        任务简述，写入 manifest.context
  SESSION_AIRCRAFT / SESSION_AIRPORT / SESSION_SCENARIO  会话上下文

运行时采集（gated，未启用时 get_collector() 返回 None，调用方零开销）：
  states.jsonl        可配置（默认 10Hz）的飞行快照 + 操纵面（FlightStateMonitor._run_loop 钩子）
  agent_actions.jsonl agent 工具调用 + Guard/执行结果（AgentToolBridge._exec_write_action 钩子）
  dialogue.jsonl      对话 + ASR 转录               （ExternalAgentChatApp 钩子）
  manifest.json       会话上下文

事件分割（按 SOP 阶段切换 + 风险事件）与 situation/workflow 重算由离线脚本完成
（data_collection/segment_events.py），生成 events/<event_id>.json 供教员打分与蒸馏使用。
所有记录对齐到统一毫秒时间戳 t_ms，为将来接生理/视觉信号留接口。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def _truthy(val: str | None) -> bool:
    return bool(val and val.strip().lower() in {"1", "true", "yes", "on"})


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUT_DIR = _PROJECT_ROOT / "data_collection"


class DataCollector:
    """线程安全的会话数据采集器。仅当 DATA_COLLECTION 启用时由 get_collector() 返回实例。"""

    def __init__(
        self,
        out_dir: Path,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.session_dir = out_dir / "sessions" / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._states_path = self.session_dir / "states.jsonl"
        self._actions_path = self.session_dir / "agent_actions.jsonl"
        self._dialogue_path = self.session_dir / "dialogue.jsonl"
        self._control_sequences_path = self.session_dir / "control_sequence_events.jsonl"
        self._lock = threading.Lock()
        self._closed = False
        self._write_manifest(context or {})

    def _write_manifest(self, context: dict[str, Any]) -> None:
        manifest = {
            "session_id": self.session_id,
            "created_at_s": time.time(),
            "schema_version": 3,
            "aircraft_profile_id": os.getenv("COPILOT_AIRCRAFT_PROFILE", "xp11-default-c172sp-v1"),
            "context": context,
        }
        (self.session_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _serialize(obj: Any) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        return obj

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def log_state(self, snapshot: Any, controls: dict[str, float] | None) -> None:
        """按监控器配置频率记录飞行快照与操纵面；默认 10Hz。"""
        if self._closed:
            return
        self._append(
            self._states_path,
            {"t_ms": self._now_ms(), "snapshot": self._serialize(snapshot), "controls": controls},
        )

    def log_agent_action(
        self,
        plan: Any,
        latest: Any,
        situation: Any,
        guard_result: Any,
        exec_result: Any,
        result: dict[str, Any],
    ) -> None:
        """agent 工具调用全链路：plan + 快照 + 态势 + Guard + 执行 + 结果。"""
        if self._closed:
            return
        record: dict[str, Any] = {
            "t_ms": self._now_ms(),
            "plan": self._serialize(plan),
            "latest_snapshot": self._serialize(latest) if latest is not None else None,
            "result": result,
        }
        if situation is not None:
            record["situation"] = {
                "phase": getattr(situation, "phase", None),
                "confidence": getattr(situation, "confidence", None),
                "risks": getattr(situation, "risks", None),
            }
        if guard_result is not None:
            record["guard"] = {
                "allowed": getattr(guard_result, "allowed", None),
                "violations": getattr(guard_result, "violations", None),
            }
        if exec_result is not None:
            record["exec"] = {
                "success": getattr(exec_result, "success", None),
                "executed": getattr(exec_result, "executed", None),
                "error": getattr(exec_result, "error", None),
            }
        self._append(self._actions_path, record)

    def log_dialogue(
        self,
        role: str,
        text: str,
        source: str = "text",
        *,
        is_final: bool = True,
    ) -> None:
        """对话与 ASR。role: pilot/agent/system；source: text/voice_asr/voice_asr_partial/proactive。"""
        if self._closed:
            return
        self._append(
            self._dialogue_path,
            {
                "t_ms": self._now_ms(),
                "role": role,
                "text": text,
                "source": source,
                "is_final": is_final,
            },
        )

    def log_control_sequence_event(self, event: Any) -> None:
        """Log control-sequence lifecycle events without duplicating 10 Hz control frames."""
        if self._closed:
            return
        self._append(
            self._control_sequences_path,
            {"t_ms": self._now_ms(), "event": self._serialize(event)},
        )

    def close(self) -> None:
        self._closed = True


_collector: DataCollector | None = None
_collector_lock = threading.Lock()


def get_collector() -> DataCollector | None:
    """全局采集器单例。DATA_COLLECTION 未启用时返回 None（调用方据此跳过，零开销）。"""
    global _collector
    if not _truthy(os.getenv("DATA_COLLECTION")):
        return None
    if _collector is not None:
        return _collector
    with _collector_lock:
        if _collector is None:
            out_dir = Path(os.getenv("DATA_COLLECTION_DIR") or _DEFAULT_OUT_DIR)
            context = {
                "mission_brief": os.getenv("MISSION_BRIEF", ""),
                "aircraft": os.getenv("SESSION_AIRCRAFT", ""),
                "airport": os.getenv("SESSION_AIRPORT", ""),
                "scenario": os.getenv("SESSION_SCENARIO", ""),
            }
            _collector = DataCollector(out_dir, context=context)
    return _collector


def reset_collector() -> None:
    """测试用：关闭并清空单例，使下一次 get_collector() 重建新会话。"""
    global _collector
    with _collector_lock:
        if _collector is not None:
            _collector.close()
        _collector = None
