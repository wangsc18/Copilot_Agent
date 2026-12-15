"""Jev selects persistent setpoints/modes; X-Plane closes the fast control loops."""
from __future__ import annotations

import json
import math
import os
import time

from .control_authority import ControlRuntimeMode
from .c172_autopilot_assist import C172AutopilotAssist, clamp
from .jev_control_runtime import JevControlRuntime


MONITOR_INTERVAL_S = 0.5
MODE_SETTLE_S = 2.0
DEFAULT_VS_OPTIONS = "-1500,-1000,-500,0,500,1000,1500"
AUTOPILOT_PLANNER_PROMPT = (
    " The low-level executor is X-Plane's BUILT-IN AUTOPILOT, not a learned model or AI pilot. "
    "Jev selects persistent setpoints and modes, not stick inputs. Include explicit numeric altitude_ft, "
    "airspeed_kts and heading_magnetic_deg targets when relevant. A requested heading takes precedence "
    "over a wings-level constraint during a turn. State final vertical_speed_fpm=0 for level maintenance "
    "without requiring zero climb rate throughout a climb. The executor offers FLCH speed-by-pitch, "
    "vertical-speed with altitude capture, heading/roll hold, explicit pitch hold and already-configured "
    "NAV tracking according to controller capabilities. Native altitude capture stays active locally; "
    "do not repeatedly replace the target with measured altitude. Preserve targets across reviews. "
    "For the C172, a local departure/power/altitude assistant complements the native autopilot. "
    "It supports takeoff from an aligned runway with the engine running: full-power roll, heading and "
    "wings-level correction, smooth rotation, then AP handoff above the configured AGL. Describe takeoff, "
    "climb and continuous altitude maintenance in the strategy. The configured rotate_kts is a departure "
    "threshold, NOT the sustained climb speed: set targets.airspeed_kts to the intended climb speed "
    "(normally controller.climb_kts). Set an explicit final altitude_ft in MSL feet. The C172 assistant "
    "also adjusts throttle and commands VS/ALT hold for aircraft without an altitude preselector. "
    "For other aircraft, autothrottle is used only when available; otherwise power remains manual. "
    "Automatic taxi, engine start, landing sequence, radio tuning and route programming are not implemented. "
    "Never promise these. Gear/flaps only change via explicit "
    "configuration_options. Keep stop_when_complete=false for persistent flight/hold tasks. "
    "Strategy acceptance is not confirmation that servos/modes engaged: check autopilot feedback."
)
AUTOPILOT_INSTRUCTIONS = (
    "Select ONE coordinated autopilot command to implement selected_tactic and the user's task. "
    "These are PERSISTENT targets and modes, not momentary stick positions. X-Plane handles attitude "
    "correction, trim and altitude capture continuously without further API calls. Prefer heading "
    "tracking for straight flight: corrective bank during a heading change is normal. roll hold is "
    "for explicit bank/attitude requirements, not a substitute for maintaining heading. FLCH tracks "
    "airspeed by pitch while climbing/descending toward the selected altitude, then captures it. "
    "VS options specify signed feet/minute and also capture the selected altitude. Select a vertical "
    "speed consistent with the direction of the target; zero VS stops progress and is NOT a way to "
    "reach a distant altitude. Final zero vertical speed in strategy.targets describes arrival, not "
    "the climb/descent. Once altitude is captured, retain the command; do not restart the climb. "
    "continue retains the already selected goal/modes, including automatic capture transitions. "
    "Use NAV only to follow an already configured valid navigation source; it does not tune radios. "
    "Configuration alternatives are absolute requested changes; preserve configuration otherwise. "
    "When controller.c172_assist is true, takeoff starts the complete local departure skill; "
    "runway_hold keeps power idle and parking brake set. Select takeoff for a cleared takeoff request, "
    "not runway_hold or replan merely because speed is still zero. Once selected, the departure skill "
    "crosses the rotation threshold and hands off locally without waiting for another Jev/API decision. "
    "altitude commands select a persistent final height and a climb/descent rate limit; the C172 assistant "
    "continuously tapers VS into altitude hold and adjusts throttle for the requested IAS. Prefer heading "
    "plus altitude for an ordinary climb-and-hold task. Do not replace the final height with stepping stones. "
    "Without this assistant or native autothrottle, power remains manual. Do not infer control "
    "success from command submission: inspect autopilot.servos_on, mode_bits and confirmation. "
    "Do not turn every tracking error into a new command. Avoid unnecessary mode switching."
)


class JevAutopilotRuntime(JevControlRuntime):
    low_level = "autopilot"
    selection_stage = "autopilot"

    def __init__(self, *, autopilot, **kwargs):
        self.autopilot = autopilot
        self._feedback = None
        self._feedback_error = None
        self._last_poll = 0.0
        self._selected = None
        self._references = {}
        self._confirmation_started = None
        self._confirmed = False
        self._last_log = 0.0
        aircraft = os.getenv("COPILOT_PLANNING_AIRCRAFT", "C172").strip().upper()
        self.assist = C172AutopilotAssist() if aircraft in {"C172", "C172SP"} else None
        self._effective_command = None
        self._last_observation_time = None
        self._manual_control = False
        self._last_logged_phase = None
        self._adopted_plan_id = None
        self.vs_options = tuple(float(x) for x in os.getenv("JEV_AP_VS_OPTIONS_FPM", DEFAULT_VS_OPTIONS).split(","))
        if not 1 <= len(self.vs_options) <= 12 or any(not math.isfinite(x) or abs(x) > 6000 for x in self.vs_options):
            raise ValueError("JEV_AP_VS_OPTIONS_FPM requires 1-12 finite rates within +/-6000")
        super().__init__(**kwargs)

    def capabilities(self):
        return {"low_level": "autopilot", "monitor_hz": 1 / MONITOR_INTERVAL_S,
                "write_policy": "native AP with local C172 departure/power/altitude assistance" if self.assist else
                                "on changed Jev command only; X-Plane runs the control loops",
                "c172_assist": self.assist is not None,
                **({"local_control_hz": self.control_hz, "rotate_kts": self.assist.tuning.rotate_kts,
                    "climb_kts": self.assist.tuning.climb_kts, "handoff_agl_ft": self.assist.tuning.handoff_agl_ft,
                    "scope": "C172 runway takeoff, climb, altitude/speed/heading hold"} if self.assist else {}),
                "vertical_speed_options_fpm": self.vs_options,
                "available": self._feedback is not None, "error": self._feedback_error,
                "native_autopilot": (self._feedback or {}).get("capabilities", {})}

    def status(self):
        with self._lock:
            return {**super().status(), "write_hz": None, "controller": self.capabilities(),
                    "autopilot": self._feedback, "autopilot_command": self._selected,
                    "effective_autopilot_command": self._effective_command,
                    "local_controller": self.assist.feedback if self.assist else None,
                    "command_confirmed": self._confirmed}

    def current_task(self):
        with self._lock:
            # A continuing hold ends on cancel/replacement, not a five-minute task lease.
            if self._active is not None and not self._active.stop_when_complete:
                return self._authorization
            return super().current_task()

    def _ready_error(self):
        error = super()._ready_error()
        if error:
            return error
        snapshot = self.read_state()
        if not self.assist and snapshot is not None and snapshot.on_ground_any:
            return "autopilot_requires_airborne_no_taxi_or_rotation_controller"
        required = "altitude_hold" if self.assist else "altitude_capture"
        if self._feedback is not None and not self._feedback["capabilities"][required]:
            return "autopilot_requires_dual_axis_and_altitude_capture"
        return None

    def _install(self, goal):
        previous = dict(self._references)
        departure_command = self._selected if self.assist and self.assist.departing else None
        self._selected = None
        self._confirmation_started = None
        self._confirmed = False
        snapshot = self.read_state()
        if snapshot is None:
            raise ValueError("Autopilot requires current state to anchor omitted targets")
        ground_start = self.assist is not None and bool(snapshot.on_ground_any)
        default_altitude = snapshot.altitude_ft + (self.assist.tuning.default_climb_ft if ground_start else 0)
        default_speed = self.assist.tuning.climb_kts if ground_start else snapshot.airspeed_kts
        self._references = {
            "altitude_ft": previous.get("altitude_ft", default_altitude),
            "airspeed_kts": previous.get("airspeed_kts", default_speed),
            "heading_magnetic_deg": previous.get("heading_magnetic_deg", snapshot.heading_magnetic_deg),
        }
        targets = {t["field"]: t["value"] for t in goal.targets}
        for name in self._references:
            if name in targets:
                self._references[name] = targets[name]
        if "heading_true_deg" in targets and "heading_magnetic_deg" not in targets:
            if snapshot.heading_magnetic_deg is None:
                raise ValueError("Magnetic heading unavailable")
            self._references["heading_magnetic_deg"] = (
                targets["heading_true_deg"] + snapshot.heading_magnetic_deg - snapshot.heading_true_deg) % 360
        if any(value is None or not math.isfinite(value) for value in self._references.values()):
            raise ValueError("Autopilot requires finite altitude, IAS and magnetic heading")
        self._references["heading_magnetic_deg"] %= 360
        super()._install(goal)
        if departure_command is not None:
            self._selected = {**departure_command, "targets": dict(self._references)}

    def _decision_candidates(self, snapshot, base, goal):
        capabilities = self._feedback["capabilities"]
        if self.assist:
            command = {"lateral": "heading", "vertical": "altitude", "targets": dict(self._references),
                       "max_vertical_speed_fpm": 500, "autothrottle": False, "configuration": {}}
            if snapshot.on_ground_any or self.assist.departing:
                candidates = {"takeoff": {**command, "operation": "takeoff"}}
                if snapshot.on_ground_any:
                    candidates["runway_hold"] = {**command, "operation": "runway_hold"}
                return candidates
            candidates = {"continue": self._selected} if self._selected else {}
            for lateral in ("heading", "nav"):
                for rate in sorted({abs(x) for x in self.vs_options if x}):
                    for index, config in enumerate(({}, *goal.configuration_options)):
                        key = f"{lateral}_altitude_{rate:g}" + (f"_config_{index}" if index else "")
                        candidates[key] = {**command, "lateral": lateral, "max_vertical_speed_fpm": rate,
                                           "configuration": dict(config)}
            return candidates
        requested = {t["field"]: t["value"] for t in goal.targets}
        lateral_modes = ["heading", "nav"]
        if capabilities["attitude_hold"] and "roll_deg" in requested:
            lateral_modes.append("roll")
        vertical_modes = [("vs", value) for value in self.vs_options]
        if capabilities["speed_by_pitch"]:
            vertical_modes.insert(0, ("flch", None))
        if capabilities["attitude_hold"] and "pitch_deg" in requested:
            vertical_modes.append(("pitch", requested["pitch_deg"]))
        candidates = {}
        if self._selected is not None:
            candidates["continue"] = self._selected
        for lateral in lateral_modes:
            for vertical, value in vertical_modes:
                targets = dict(self._references)
                if lateral == "roll":
                    targets["roll_deg"] = requested["roll_deg"]
                if vertical == "vs":
                    targets["vertical_speed_fpm"] = value
                if vertical == "pitch":
                    targets["pitch_deg"] = value
                for index, config in enumerate(({}, *goal.configuration_options)):
                    label = f"{lateral}_{vertical}"
                    if value is not None:
                        label += f"_{'up' if value >= 0 else 'down'}_{abs(value):g}"
                    if index:
                        label += f"_config_{index}"
                    candidates[label] = {"lateral": lateral, "vertical": vertical,
                                         "targets": targets, "autothrottle": capabilities["autothrottle"],
                                         "configuration": dict(config)}
        return candidates

    def _decision_context(self, state):
        state.update(controller=self.capabilities(), autopilot=self._feedback,
                     current_command=self._selected, command_confirmed=self._confirmed,
                     local_controller=self.assist.feedback if self.assist else None)
        for key in ("base_vector", "channel_order", "max_hold_s"):
            state.pop(key, None)
        return state

    def _decide_once(self):
        with self._lock:
            if self._feedback is None or self._feedback_error:
                return
        super()._decide_once()

    def _select_action(self, state, candidates, goal):
        return self.client._choose("autopilot", state, AUTOPILOT_INSTRUCTIONS,
                                   {key: json.dumps(value) for key, value in candidates.items()})

    def _choice_details(self, selection):
        return {"autopilot_command": selection, "low_level": "autopilot"}

    def _accept_selection(self, selection, snapshot):
        if self.assist and selection.get("operation") == "takeoff" and snapshot.on_ground_any and not self.assist.departing:
            self.assist.begin_departure(snapshot)
        if selection != self._selected:
            self._selected = selection
            self._pending_applied_log = True
            self._confirmed = False
        self._reason = "autopilot_tracking"

    def _tick(self, now_monotonic):
        with self._lock:
            polled = False
            if now_monotonic - self._last_poll >= MONITOR_INTERVAL_S:
                self._last_poll = now_monotonic
                try:
                    self._feedback = self.autopilot.read()
                    self._feedback_error = None
                    polled = True
                except Exception as exc:
                    self._feedback = None
                    self._feedback_error = f"{type(exc).__name__}: {exc}"
            if self._active is None:
                return
            if self.current_task() is None:
                self.cancel("task_authorization_expired")
                return
            snapshot = self.read_state()
            if snapshot is None or not 0 <= time.time() - snapshot.timestamp_s <= self.max_state_age_s:
                self._reason = "autopilot_observation_unavailable"
                return
            if snapshot.sim_paused or snapshot.sim_in_replay:
                return
            values = self._state_values(snapshot)
            if not self._history or snapshot.timestamp_s - self._history[-1]["timestamp_s"] >= MONITOR_INTERVAL_S:
                self._history.append(values)
            if self._feedback is None:
                self._reason = "autopilot_readback_unavailable"
                self._request_replan(self._reason)
                return
            if self._selected is None:
                return
            observation_time = snapshot.flight_time_s if snapshot.flight_time_s is not None else snapshot.timestamp_s
            dt = 1 / self.control_hz if self._last_observation_time is None else observation_time - self._last_observation_time
            self._last_observation_time = observation_time
            if dt <= 0:
                return
            dt = clamp(dt, 0.001, 0.25)
            if polled and self._effective_command and self.mode == ControlRuntimeMode.ACTIVE:
                confirmed = self.autopilot.matches(self._effective_command, self._feedback)
                if confirmed and not self._confirmed:
                    self._applied_decisions += 1
                self._confirmed = confirmed
            effective = self._selected
            throttle = None
            if self.assist:
                manual_plan = None
                if self._selected.get("operation") == "runway_hold" and snapshot.on_ground_any:
                    manual_plan = self.assist.hold_on_runway()
                elif self.assist.departing:
                    manual_plan = self.assist.departure(snapshot, dt)
                if manual_plan is not None:
                    if self.mode == ControlRuntimeMode.ACTIVE:
                        if not self._manual_control:
                            self.autopilot.begin_takeoff()
                            self._manual_control = True
                        self._last_write_result = self.write_action(manual_plan)
                        if not self._last_write_result.get("ok"):
                            raise RuntimeError(f"C172 departure write failed: {self._last_write_result}")
                    else:
                        self._last_write_result = {"ok": True, "sent": False, "mode": "shadow"}
                    self._effective_command = None
                    self._reason = self.assist.phase
                    self._confirmed = False
                    self._log_adopted_command()
                    self._log_feedback(now_monotonic, values)
                    return
                effective, throttle = self.assist.airborne(self._selected, snapshot, self._feedback, dt)
            if effective != self._effective_command:
                old = self._effective_command
                mode_changed = old is None or any(old[k] != effective[k] for k in ("lateral", "vertical"))
                if self.mode == ControlRuntimeMode.ACTIVE:
                    self._last_write_result = self.autopilot.apply(effective)
                    if mode_changed:
                        self._confirmation_started = now_monotonic
                        self._confirmed = False
                else:
                    self._last_write_result = {"ok": True, "sent": False, "mode": "shadow"}
                self._effective_command = effective
                self._manual_control = False
                outcome = {"command": effective, "write_result": self._last_write_result}
                self._outcomes.append(outcome)
                self._trace({"event": "autopilot_command", "plan_id": self._active.plan_id, **outcome})
                if mode_changed or self._pending_applied_log:
                    self._emit("submitted" if self.mode == ControlRuntimeMode.ACTIVE else "shadow_only",
                               "autopilot_command_sent" if self.mode == ControlRuntimeMode.ACTIVE else "autopilot_preview",
                               plan_id=self._active.plan_id, task_id=self._task_id(), details=outcome)
                self._pending_applied_log = False
            if self.mode == ControlRuntimeMode.ACTIVE:
                if throttle is not None:
                    self.autopilot.write_throttle(throttle)
                if not self._confirmed and self._confirmation_started is not None and now_monotonic - self._confirmation_started > MODE_SETTLE_S:
                    self._reason = "autopilot_not_confirmed"
                    self._request_replan(self._reason)
                elif self._confirmed:
                    self._reason = "autopilot_tracking"
            self._log_adopted_command()
            self._log_feedback(now_monotonic, values)

    def _log_adopted_command(self):
        if self._adopted_plan_id == self._active.plan_id:
            return
        self._adopted_plan_id = self._active.plan_id
        details = {"command": self._selected, "effective_command": self._effective_command,
                   "confirmed": self._confirmed, "write_result": self._last_write_result,
                   "mode": self.mode.value,
                   "strategy_to_controller_ms": round((time.monotonic() - self._started_monotonic) * 1000, 1)}
        self._trace({"event": "controller_command_adopted", "plan_id": self._active.plan_id, **details})
        self._emit("running" if self.mode == ControlRuntimeMode.ACTIVE else "shadow_only",
                   "controller_command_adopted", plan_id=self._active.plan_id, task_id=self._task_id(), details=details)

    def _log_feedback(self, now, values):
        phase = self.assist.phase if self.assist else None
        if now - self._last_log < 1.0 and phase == self._last_logged_phase:
            return
        self._last_log, self._last_logged_phase = now, phase
        details = {"command": self._selected, "effective_command": self._effective_command,
                   "confirmed": self._confirmed, "feedback": self._feedback, "state": values,
                   "local_controller": self.assist.feedback if self.assist else None,
                   "write_result": self._last_write_result}
        self._trace({"event": "autopilot_feedback", "plan_id": self._active.plan_id, **details})
        self._emit("running" if self._confirmed or self._manual_control else "waiting", "autopilot_feedback",
                   plan_id=self._active.plan_id, task_id=self._task_id(), details=details)

    def cancel(self, reason, **kwargs):
        with self._lock:
            if self.mode == ControlRuntimeMode.ACTIVE:
                self._last_write_result = self.autopilot.release()
            self._selected = None
            self._references.clear()
            self._confirmed = False
            self._confirmation_started = None
            self._effective_command = None
            self._last_observation_time = None
            self._manual_control = False
            if self.assist:
                self.assist.reset()
            kwargs["release_controls"] = False
            super().cancel(reason, **kwargs)

    def stop(self):
        super().stop()
        self.autopilot.close()
