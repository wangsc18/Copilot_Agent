from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from .control_authority import ControlRuntimeMode
from .control_sequence import CONTROL_CHANNELS, quantize_controls
from .control_sequence_runtime import ControlSequenceRuntime, ControlTaskAuthorization
from .jev_control import JevClient, JevGoal, control_candidates
from .navigation_context import build_navigation_context


STATE_FIELDS = (
    "timestamp_s", "altitude_ft", "radio_altitude_ft", "airspeed_kts", "ground_speed_kts",
    "vertical_speed_fpm", "pitch_deg", "roll_deg", "heading_true_deg", "heading_magnetic_deg",
    "pitch_rate_deg_s", "roll_rate_deg_s", "yaw_rate_deg_s", "angle_of_attack_deg", "sideslip_deg",
    "throttle_cmd", "pitch_control_ratio", "roll_control_ratio", "yaw_control_ratio",
    "elevator_trim_ratio", "flaps_ratio", "gear_ratio", "speedbrake_ratio", "park_brake_ratio",
    "on_ground_any", "sim_running_time_s", "sim_paused", "sim_speed_actual",
    "altitude_msl_m", "latitude_deg", "longitude_deg", "wind_speed_kt", "wind_direction_deg",
    "flight_path_pitch_deg", "flight_path_heading_deg", "true_airspeed_m_s",
    "normal_load_g", "axial_load_g", "side_load_g", "throttle_used_ratio",
    "left_brake_ratio", "right_brake_ratio", "actual_elevator_deg",
    "actual_left_aileron_deg", "actual_right_aileron_deg", "actual_rudder_deg",
    "actual_flap_ratio", "actual_speedbrake_ratio", "aileron_trim_ratio", "rudder_trim_ratio",
    "flight_time_s", "sim_in_replay",
)


class JevControlRuntime(ControlSequenceRuntime):
    """Run LLM strategy -> Jev tactical intent -> Jev joint controls -> direct writes."""

    low_level = "direct"
    selection_stage = "control"

    def __init__(self, *, read_state, write_action, mode=None, on_event=None,
                 control_signs=(1.0, 1.0, 1.0), client=None, trace_dir=None, read_summary=None):
        super().__init__(write_action=write_action, mode=mode, on_event=on_event)
        self.read_state = read_state
        self.read_summary = read_summary
        self.control_signs = control_signs
        self.client = client or JevClient()
        self.decision_hz = float(os.getenv("JEV_DECISION_HZ", "2"))
        self.max_hold_s = float(os.getenv("JEV_MAX_HOLD_S", "2.0"))
        self.max_state_age_s = float(os.getenv("JEV_MAX_STATE_AGE_S", "2.0"))
        self.steps = tuple(int(x.strip()) for x in os.getenv("JEV_CONTROL_STEPS", "3,3,3,5").split(","))
        if not 0.1 <= self.decision_hz <= 10 or not 0.1 <= self.max_hold_s <= 10 or not 0.1 <= self.max_state_age_s <= 10:
            raise ValueError("invalid JEV frequency/age/hold settings")
        if len(self.steps) != 4 or any(not 1 <= x <= 100 for x in self.steps):
            raise ValueError("JEV_CONTROL_STEPS must contain four integers in [1,100]")
        self.trace_path = Path(trace_dir or os.getenv("JEV_TRACE_DIR", ".tmp/jev_control")) / (
            time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6] + ".jsonl")
        self._trace_lock = threading.Lock()
        self._worker = None
        self._selected_at = 0.0
        self._observation_time = 0.0
        self._pending_applied_log = False
        self._history = deque(maxlen=12)
        self._outcomes = deque(maxlen=4)
        self._last_decision = None
        self._current_tactic = None
        self._applied_decisions = 0

    def start(self):
        super().start()
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._decision_loop, daemon=True, name="jev_decision_worker")
            self._worker.start()

    def stop(self):
        super().stop()
        if self._worker is not None:
            self._worker.join(timeout=self.client.timeout_s + 1)
        if self._worker is None or not self._worker.is_alive():
            self.client.close()

    def _ready_error(self):
        if self.mode == ControlRuntimeMode.MANUAL:
            return "control_mode_manual"
        return self.client.configuration_error()

    def _install(self, goal: JevGoal):
        self._active = goal
        self._started_monotonic = time.monotonic()
        self._replan_emitted = False
        self._pending_applied_log = False
        self._current_tactic = None
        self._last_decision = None
        self._outcomes.clear()
        self._applied_decisions = 0
        self._reason = "waiting_for_jev"
        self._trace({"event": "strategy", "strategy": goal.to_dict(), "task": self._authorization.description,
                     "generation": self._authorization.generation, "decision_hz": self.decision_hz,
                     "write_hz": self.control_hz, "steps": self.steps, "model": self.client.model})

    def authorize_and_submit(self, description, plan, *, source="pilot", expected_current_generation, ttl_s=300.0):
        with self._lock:
            error = self._ready_error()
            if error:
                return {"ok": False, "error": error}
            previous = self.current_task()
            if expected_current_generation != (None if previous is None else previous.generation):
                return {"ok": False, "error": "stale_task_generation"}
            old = self._active
            self._generation += 1
            now = time.time()
            self._authorization = ControlTaskAuthorization(
                "task-" + uuid.uuid4().hex[:12], description.strip(), source, now,
                now + max(10.0, ttl_s), self._generation,
                None if previous is None else previous.description,
                None if old is None else old.to_dict())
            self._install(plan)
            return self._accepted(plan, "replaced" if old else "active")

    def submit(self, plan, *, expected_task_generation=None, predecessor_plan_id=None, replace_active=False):
        with self._lock:
            error = self._ready_error()
            if error:
                return {"ok": False, "error": error}
            task = self.current_task()
            if task is None:
                return {"ok": False, "error": "task_not_authorized"}
            if expected_task_generation is not None and expected_task_generation != task.generation:
                return {"ok": False, "error": "stale_task_generation"}
            if predecessor_plan_id is not None and (self._active is None or self._active.plan_id != predecessor_plan_id):
                return {"ok": False, "error": "stale_predecessor_plan"}
            self._install(plan)
            return self._accepted(plan, "replaced")

    def _accepted(self, goal, disposition):
        result = {"ok": True, "accepted": True, "backend": "jev_control", "mode": self.mode.value,
                  "low_level": self.low_level,
                  "disposition": disposition, "plan_id": goal.plan_id, "task_id": self._task_id(),
                  "task_generation": self._authorization.generation, "trace_path": str(self.trace_path)}
        self._emit("accepted", "strategy_accepted", plan_id=goal.plan_id, task_id=self._task_id(),
                   details={**result, "plan": goal.to_dict()})
        return result

    def status(self):
        with self._lock:
            result = super().status()
            result.update(backend="jev_control", last_decision=self._last_decision,
                          low_level=self.low_level,
                          current_tactic=self._current_tactic if self._active else None,
                          recent_decisions=list(self._outcomes),
                          trace_path=str(self.trace_path), decision_hz=self.decision_hz,
                          write_hz=self.control_hz)
            return result

    def replan_failed(self, plan_id):
        with self._lock:
            if self._active is not None and self._active.plan_id == plan_id:
                self._replan_emitted = False
                self._started_monotonic = time.monotonic()

    @staticmethod
    def _state_values(snapshot):
        return {name: round(float(value), 4) for name in STATE_FIELDS
                if isinstance((value := getattr(snapshot, name, None)), (int, float)) and math.isfinite(value)}

    def _base_vector(self, snapshot):
        if self._last_vector is not None:
            return self._last_vector
        raw = {
            "set_pitch_cmd": (snapshot.pitch_control_ratio or 0.0) * self.control_signs[0],
            "set_roll_cmd": (snapshot.roll_control_ratio or 0.0) * self.control_signs[1],
            "set_rudder_cmd": (snapshot.yaw_control_ratio or 0.0) * self.control_signs[2],
            "set_throttle": snapshot.throttle_cmd, "set_speedbrake": snapshot.speedbrake_ratio,
            "set_flaps": snapshot.flaps_ratio, "set_gear": snapshot.gear_ratio,
            "parkbrake": snapshot.park_brake_ratio,
        }
        return quantize_controls(raw)

    def _request_replan(self, reason):
        if self._replan_emitted or self._active is None:
            return
        self._replan_emitted = True
        self._emit("replan_required", reason, plan_id=self._active.plan_id, task_id=self._task_id(),
                   details={"task_generation": self._authorization.generation, "last_decision": self._last_decision})

    def _tick(self, now_monotonic):
        with self._lock:
            if self._active is None:
                return
            if self.current_task() is None:
                self.cancel("task_authorization_expired")
                return
            snapshot = self.read_state()
            if snapshot is not None:
                values = self._state_values(snapshot)
                if not self._history or values.get("timestamp_s", 0) - self._history[-1]["timestamp_s"] >= 0.45:
                    self._history.append(values)
            if self._last_vector is None:
                return
            stale = snapshot is None or not 0 <= time.time() - snapshot.timestamp_s <= self.max_state_age_s
            paused = snapshot is not None and bool(snapshot.sim_paused)
            if stale or paused or now_monotonic - self._selected_at > self.max_hold_s:
                self._last_vector = None
                self._release_primary_axes()
                self._reason = "observation_unavailable" if stale or paused else "decision_expired"
                self._emit("waiting", self._reason, plan_id=self._active.plan_id, task_id=self._task_id())
                return
            if self.mode == ControlRuntimeMode.ACTIVE:
                self._last_write_result = self._write_vector(self._last_vector)
                if not self._last_write_result.get("ok"):
                    self.cancel("control_write_failed")
                    return
            if self._pending_applied_log:
                applied = self.mode == ControlRuntimeMode.ACTIVE
                if applied:
                    self._applied_decisions += 1
                outcome = {"plan_id": self._active.plan_id, "vector": self._last_vector,
                           "tactic_id": (self._last_decision or {}).get("tactic_id"),
                           "observation": (self._last_decision or {}).get("observed_state"),
                           "applied_at_s": time.time() if applied else None,
                           "executed": applied, "write_result": self._last_write_result}
                self._outcomes.append(outcome)
                self._trace({"event": "applied" if self.mode == ControlRuntimeMode.ACTIVE else "shadow_only",
                             "plan_id": self._active.plan_id, "vector": self._last_vector,
                             "tactic_id": (self._last_decision or {}).get("tactic_id"),
                             "observation_timestamp_s": self._observation_time, "result": self._last_write_result})
                self._emit("applied" if applied else "shadow_only", "jev_control_written" if applied else "jev_control_preview",
                           plan_id=self._active.plan_id, task_id=self._task_id(), details=outcome)
                self._pending_applied_log = False

    def _decision_loop(self):
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self._decide_once()
            except Exception as exc:
                with self._lock:
                    self._reason = "jev_request_failed"
                self._emit("failed", "jev_request_failed", details={"error": f"{type(exc).__name__}: {exc}"})
            self._stop_event.wait(max(0.05, 1.0 / self.decision_hz - (time.monotonic() - started)))

    def _decision_candidates(self, snapshot, base, goal):
        return control_candidates(base, self.steps, goal)

    def _decision_context(self, state):
        return state

    def _select_action(self, state, candidates, goal):
        return self.client.decide(state, candidates, goal)

    def _choice_details(self, selection):
        return {"vector": selection}

    def _accept_selection(self, selection, snapshot):
        self._last_vector = selection
        self._selected_at = time.monotonic()
        self._observation_time = snapshot.timestamp_s
        self._pending_applied_log = True
        self._reason = "jev_controlling"

    def _decide_once(self):
        with self._lock:
            goal, task = self._active, self.current_task()
            if goal is None or task is None:
                return
        cycle_started = time.monotonic()
        selected_tactic = None
        tactic_confidence = None
        review = None
        latencies = {}
        # Questions in one Jev request are independent. Chain calls so control really
        # depends on the selected intent, refreshing observations between the calls.
        for stage in ("tactic", self.selection_stage):
            summary = self.read_summary() if self.read_summary is not None else None
            with self._lock:
                current = self.current_task()
                if self._stop_event.is_set() or current is None or current.generation != task.generation or self._active is not goal:
                    return
                snapshot = self.read_state()
                if snapshot is None or not 0 <= time.time() - snapshot.timestamp_s <= self.max_state_age_s or snapshot.sim_paused:
                    return
                base = self._base_vector(snapshot)
                candidates = self._decision_candidates(snapshot, base, goal) if stage != "tactic" else {}
                latest = self._state_values(snapshot)
                latest["aircraft_systems"] = getattr(snapshot, "aircraft_systems", None)
                state = {"task": task.description, "strategy": goal.to_dict(), "latest": latest,
                         "history_5s": [x for x in self._history if snapshot.timestamp_s - x["timestamp_s"] <= 5],
                         "navigation": build_navigation_context(snapshot), "recent_decisions": list(self._outcomes),
                         "execution_feedback": {"applied_decisions": self._applied_decisions,
                                                "strategy_age_s": round(time.monotonic() - self._started_monotonic, 2),
                                                "review_pending": self._replan_emitted,
                                                "last_write_result": self._last_write_result},
                         "previous_tactic": self._current_tactic, "selected_tactic": selected_tactic,
                         "base_vector": base, "channel_order": CONTROL_CHANNELS,
                         "nominal_decision_interval_s": 1.0 / self.decision_hz, "max_hold_s": self.max_hold_s,
                         "mode": self.mode.value}
                state = self._decision_context(state)
                if summary is not None:
                    state["summary"] = summary
                    state.pop("history_5s", None)
            # Do not hold the runtime lock during remote calls: writes/cancel stay responsive.
            started = time.monotonic()
            try:
                response = (self.client.choose_tactic(state, goal) if stage == "tactic"
                            else self._select_action(state, candidates, goal))
            except Exception as exc:
                self._trace({"event": "request_error", "stage": stage, "plan_id": goal.plan_id, "state": state,
                             "candidates": candidates, "error": f"{type(exc).__name__}: {exc}"})
                raise
            latencies[stage] = round((time.monotonic() - started) * 1000, 1)
            answer = response["answers"][stage]
            choice = answer["choice"]
            with self._lock:
                current = self.current_task()
                obsolete = self._stop_event.is_set() or current is None or current.generation != task.generation or self._active is not goal
                too_old = time.time() - snapshot.timestamp_s > self.max_state_age_s
                self._trace({"event": "discarded" if obsolete or too_old else "decision", "stage": stage,
                             "plan_id": goal.plan_id, "state": state, "candidates": candidates,
                             "response": response, "latency_ms": latencies[stage],
                             "reason": "task_changed" if obsolete else ("observation_expired" if too_old else None)})
                if obsolete or too_old:
                    self._emit("discarded", "task_changed" if obsolete else "observation_expired",
                               plan_id=goal.plan_id, task_id=task.task_id,
                               details={"stage": stage, "latency_ms": latencies[stage]})
                    return
                if stage == "tactic":
                    review = response["answers"]["review"]
                if stage == "tactic" and choice != "complete":
                    rule = next(rule for rule in goal.decision_rules if rule["id"] == choice)
                    previous = self._current_tactic or {}
                    changed = previous.get("id") != choice
                    selected_tactic = {**rule, "since_timestamp_s": snapshot.timestamp_s if changed else previous["since_timestamp_s"]}
                    self._current_tactic = selected_tactic
                    tactic_confidence = answer.get("confidence")
                    if changed:
                        self._emit("decision", "jev_tactic_selected", plan_id=goal.plan_id, task_id=task.task_id,
                                   details={**selected_tactic, "confidence": tactic_confidence, "latency_ms": latencies[stage]})
                    continue
                self._last_decision = {"plan_id": goal.plan_id, "choice": choice, "confidence": answer.get("confidence"),
                                       "tactic_id": (selected_tactic or {}).get("id", choice),
                                       "tactic_confidence": tactic_confidence,
                                       "strategy_review": review,
                                       "latency_ms": round((time.monotonic() - cycle_started) * 1000, 1),
                                       "stage_latency_ms": dict(latencies),
                                       "observation_timestamp_s": snapshot.timestamp_s, "observed_state": latest,
                                       "candidate_count": len(candidates),
                                       **self._choice_details(candidates.get(choice))}
                if choice == "complete" and goal.stop_when_complete:
                    self.request_cancel("jev_task_completed")
                    self._emit("completed", "jev_task_completed", plan_id=goal.plan_id, task_id=task.task_id)
                elif choice in candidates:
                    self._accept_selection(candidates[choice], snapshot)
                    if review and review["choice"] == "replan":
                        self._request_replan("jev_requested_replan")
                else:
                    raise ValueError("unknown Jev choice")
                self._emit("decision", "jev_choice", plan_id=goal.plan_id, task_id=task.task_id,
                           details=self._last_decision)
                return

    def _trace(self, record: dict[str, Any]):
        with self._trace_lock:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"timestamp_s": time.time(), **record}, ensure_ascii=False) + "\n")
