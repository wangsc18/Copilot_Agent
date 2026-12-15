"""Atomic skill execution shared by online collaboration and offline X-Plane trials."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import replace

from .c172_autopilot_assist import clamp
from .control_authority import ControlRuntimeMode
from .flight_skills import (COMPLETION_STANDARDS, UNSUPPORTED, catalog, condition_matches,
                            merge_amendment, slot, transitions_ready, validate_keep)
from .jev_autopilot_runtime import JevAutopilotRuntime, MODE_SETTLE_S, MONITOR_INTERVAL_S
from .jev_control_runtime import JevControlRuntime
from .jev_control import parse_jev_goal
from .initial_response import execution_reference
from .navigation_context import build_navigation_context
from .xplane_autopilot import ALT_HOLD, AP_RETRY_INTERVAL_S, AutopilotReadbackError


SELECTOR_PROMPT = """Select one eligible atomic-skill bundle for the ongoing task.
continue retains the CURRENT bundle and all local feedback loops. Transition options have already
passed their measured-state conditions. Do not choose a later phase before its conditions hold.
review asks the LLM to revise this composition while current control continues; use it for a new
uncovered situation, failed actuator/mode feedback or a persistent contradiction, not ordinary
tracking errors during acceleration or capture. Policy review never means stop controlling.
Use latest aircraft systems, ordered trends, navigation validity and execution feedback together.
No raw control selection is required. Local transitions run even while this API request is pending.
"""
SKILL_REVIEW_COOLDOWN_S = 10.0


class FlightSkillRuntime(JevAutopilotRuntime):
    supports_skill_policy = True
    def __init__(self, *, decision_source="jev", **kwargs):
        if decision_source not in {"jev", "reference"}:
            raise ValueError("decision_source must be jev or reference")
        self.decision_source = decision_source
        self._stage_id = None
        self._stage_revision = 0
        self._config_applied = {}
        self._power_skill = None
        self._amending = False
        self._departure_hold = None
        self._handoff_command = None
        self._last_ap_attempt = float("-inf")
        self._skill_feedback = {}
        self._stable_times = {}
        self._conditions_held = set()
        self._stage_executed_at = None
        self._last_sample_timestamp = None
        self._last_skill_tick = None
        self._config_written_at = {}
        self._ap_feedback_at = float("-inf")
        self._command_written_at = float("inf")
        self._applied_requests = {}
        self._review_after_s = None
        self._pending_transition = None
        self._intervention = None
        self._review_deferred_until = 0.0
        self._glide_stable_since = None
        super().__init__(**kwargs)

    def _ready_error(self):
        if self.mode == ControlRuntimeMode.MANUAL:
            return "control_mode_manual"
        return self.client.configuration_error() if self.decision_source == "jev" else None

    def capabilities(self):
        result = super().capabilities()
        result.update(execution="skills", skill_schema_version=3,
                      atomic_skills=catalog((self._feedback or {}).get("capabilities"), self.assist is not None),
                      unsupported_skills=UNSUPPORTED, decision_source=self.decision_source)
        if self.assist:
            result["rotation_pitch_deg"] = self.assist.tuning.rotation_pitch_deg
            result["glide_kts"] = self.assist.tuning.glide_kts
            result["glide_reference"] = "X-Plane C172 Pilot Operating Manual, Vg; configurable experiment reference"
        result["exception_intervention"] = True
        return result

    def status(self):
        with self._lock:
            return {**super().status(), "skill_stage": self._stage_id, "stage_revision": self._stage_revision,
                    "configuration_applied": copy.deepcopy(self._config_applied),
                    "skill_feedback": copy.deepcopy(self._skill_feedback),
                    "transition_holds": [{"to": t["to"], "elapsed_s": self._stable_times.get(i, 0),
                                          "stable_for_s": t.get("stable_for_s", 0)}
                                         for i, t in enumerate(self._stage()["transitions"])] if self._stage_id else [],
                    "execution_status": ("idle" if self._active is None else "preview_only"
                                         if self.mode != ControlRuntimeMode.ACTIVE else "action_executed"
                                         if self._stage_executed_at is not None else "plan_accepted"),
                    "request_id": (self._active.skill_policy or {}).get("request_id") if self._active else None,
                    "intervention": copy.deepcopy(self._intervention),
                    "handoff_pending": self._handoff_command is not None}

    def _trace(self, record):
        active = getattr(self, "_active", None)
        policy = active.skill_policy if active else None
        super()._trace({"request_id": (policy or {}).get("request_id"),
                       "plan_id": active.plan_id if active else None, "stage_id": self._stage_id, **record})

    def _stage(self):
        return next(s for s in self._active.skill_policy["stages"] if s["id"] == self._stage_id)

    @staticmethod
    def _nav_available(skill, snapshot):
        context = build_navigation_context(snapshot)
        source = skill["params"]["source"]
        return (context["hsi_source"].get("label") == source
                and context[source].get("horizontal_signal_valid") is True)

    def _validate_policy(self, policy, snapshot):
        caps = self._feedback["capabilities"]
        supported = {s["id"] for s in catalog(caps, self.assist is not None) if s["supported"]}
        for stage in policy["stages"]:
            skills = {slot(s): s for s in stage["skills"]}
            ground = skills.get("lateral", {}).get("skill") == "ground_track"
            for item in skills.values():
                name, params = item["skill"], item["params"]
                if name not in supported:
                    raise ValueError(f"unsupported by this aircraft: {name}")
                if name == "pitch_transition" and not ground and not caps["attitude_hold"]:
                    raise ValueError("airborne pitch hold requires native attitude capability")
                if name == "airspeed_hold":
                    if params["via"] == "pitch" and not caps["speed_by_pitch"]:
                        raise ValueError("IAS-by-pitch unavailable on this autopilot")
                    if params["via"] == "throttle" and not (self.assist or caps["autothrottle"]):
                        raise ValueError("IAS-by-throttle unavailable")
                if name == "nav_track" and not self._nav_available(item, snapshot):
                    raise ValueError("NAV requires the selected, configured and valid source")
                if name == "glide_airspeed":
                    if not self.assist or not caps["dual_axis"]:
                        raise ValueError("glide_airspeed requires C172 assistance and dual-axis native AP")
                    if skills.get("power", {}).get("skill") != "throttle_hold":
                        raise ValueError("glide_airspeed requires explicit throttle_hold, not throttle-based speed control")
            if ground:
                if skills.get("vertical", {}).get("skill") not in {None, "pitch_transition"}:
                    raise ValueError("ground_track pairs with departure pitch, not airborne altitude/VS")
                if skills.get("power", {}).get("skill") != "throttle_hold":
                    raise ValueError("ground_track requires an explicit fixed-power skill")
            elif "lateral" in skills or "vertical" in skills:
                if not {"lateral", "vertical"} <= skills.keys():
                    raise ValueError("airborne bundles require lateral and vertical skills; use amend for a partial edit")

    def _prepare(self, plan):
        snapshot = self.read_state()
        if snapshot is None:
            raise ValueError("current state unavailable")
        self._feedback = self.autopilot.read()
        self._ap_feedback_at = time.monotonic()
        self._feedback_error = None
        policy = plan.skill_policy
        amend = policy["update"] == "amend"
        if amend and self._active is not None:
            if self._active.skill_policy is None:
                raise ValueError("replace the legacy strategy once before amending atomic skills")
            policy = merge_amendment(self._active.skill_policy, policy, self._stage_id)
        else:
            policy = copy.deepcopy(policy)
        self._validate_policy(policy, snapshot)
        first = next(s for s in policy["stages"] if s["id"] == policy["initial_stage"])
        has_flight_modes = any(slot(s) in {"lateral", "vertical"} for s in first["skills"])
        if snapshot.on_ground_any and has_flight_modes and not any(s["skill"] == "ground_track" for s in first["skills"]):
            raise ValueError("on the runway, start with ground_track; native AP cannot perform the takeoff roll")
        if (self.assist and not snapshot.on_ground_any and snapshot.radio_altitude_ft is not None
                and snapshot.radio_altitude_ft >= self.assist.tuning.handoff_agl_ft
                and any(s["skill"] == "ground_track" for s in first["skills"])):
            raise ValueError("airborne above departure handoff: initial_stage must select an airborne bundle")
        return replace(plan, objective=policy["objective"], skill_policy=policy), amend

    def validate_proposal(self, plan):
        """Check aircraft/stage compatibility before the planner's bounded repair; never install or write."""
        with self._lock:
            self._prepare(plan)

    def authorize_and_submit(self, description, plan, **kwargs):
        if plan.skill_policy is None:
            return super().authorize_and_submit(description, plan, **kwargs)
        with self._lock:
            request_id = plan.skill_policy.get("request_id")
            if request_id and request_id in self._applied_requests:
                return {**copy.deepcopy(self._applied_requests[request_id]), "deduped": True}
            try:
                prepared, amend = self._prepare(plan)
            except (ValueError, RuntimeError) as exc:
                return {"ok": False, "error": "invalid_skill_policy", "detail": str(exc)}
            previous = self.current_task()
            if kwargs.get("expected_current_generation") != (previous.generation if previous else None):
                return {"ok": False, "error": "stale_task_generation"}
            self._amending = amend
            try:
                if amend and previous is not None:
                    result = JevControlRuntime.submit(self, prepared, expected_task_generation=previous.generation)
                    if result.get("ok"):
                        result["disposition"] = "amended"
                        self._authorization = replace(self._authorization, description=prepared.objective)
                else:
                    result = super().authorize_and_submit(prepared.objective, prepared, **kwargs)
                if result.get("ok") and request_id:
                    result.update(request_id=request_id, resolved_targets=prepared.skill_policy.get("user_targets", []))
                    self._applied_requests[request_id] = copy.deepcopy(result)
                    self._trace({"event": "request_applied", **result})
                if result.get("ok") and not amend and kwargs.get("source", "pilot") != "exception":
                    if self._intervention:
                        self._trace({"event": "exception_superseded_by_user", "intervention": self._intervention})
                    self._intervention = None
                return result
            finally:
                self._amending = False

    def submit(self, plan, *, expected_stage_revision=None, **kwargs):
        if plan.skill_policy is None:
            return super().submit(plan, **kwargs)
        with self._lock:
            try:
                if expected_stage_revision is not None and expected_stage_revision != self._stage_revision:
                    return {"ok": False, "error": "stale_stage_revision"}
                prepared, self._amending = self._prepare(plan)
                if self._active is not None and self._active.skill_policy is not None:
                    self._validate_review(prepared.skill_policy)
                    prepared = replace(prepared, objective=prepared.skill_policy["objective"])
                return super().submit(prepared, **kwargs)
            except (ValueError, RuntimeError) as exc:
                return {"ok": False, "error": "invalid_skill_policy", "detail": str(exc)}
            finally:
                self._amending = False

    def apply_initial_response(self, library, key, context):
        """Install one authored response without waiting for the reasoning model."""
        with self._lock:
            reference = execution_reference(context)
            if reference != execution_reference({"control": self.status()}):
                return {"ok": False, "error": "stale_initial_response"}
            metadata = library.metadata(key)
            previous = (self._intervention or {}).get("initial_response") or {}
            if (previous.get("id"), previous.get("version")) == (key, metadata["version"]):
                return {"ok": True, "deduped": True, "disposition": "already_active", "policy_id": key}
            observed = (context.get("latest") or {}).get("timestamp_s")
            if not isinstance(observed, (int, float)) or not 0 <= time.time() - observed <= self.max_state_age_s:
                return {"ok": False, "error": "stale_initial_observation"}
            try:
                policy = library.bind(key, context)
                if policy is None:
                    return {"ok": False, "error": "response_has_no_control_policy"}
                metadata["selected_observation_timestamp_s"] = observed
                metadata["submitted_at_s"] = time.time()
                result = self.interrupt(parse_jev_goal(policy), reason=metadata["effect"],
                    evidence=[f"Jev selected {key}", f"Observed state timestamp: {observed}"],
                    initial_response=metadata, **reference)
                self._trace({"event": "initial_response_submitted", "response": metadata,
                             "bound_policy": policy, "result": result})
                return result
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                return {"ok": False, "error": "invalid_initial_response", "detail": str(exc)}

    def interrupt(self, plan, *, reason, evidence, expected_task_generation, predecessor_plan_id,
                  expected_stage_revision, initial_response=None):
        """Explicit exception transaction, separate from target-preserving routine reviews."""
        with self._lock:
            task = self.current_task()
            if task is None or task.generation != expected_task_generation:
                return {"ok": False, "error": "stale_task_generation"}
            if self._active is None or self._active.plan_id != predecessor_plan_id:
                return {"ok": False, "error": "stale_predecessor_plan"}
            if self._stage_revision != expected_stage_revision:
                return {"ok": False, "error": "stale_stage_revision"}
            if not isinstance(reason, str) or not reason.strip() or not evidence:
                return {"ok": False, "error": "exception_evidence_required"}
            snapshot = self.read_state()
            if snapshot is None or not 0 <= time.time() - snapshot.timestamp_s <= self.max_state_age_s:
                return {"ok": False, "error": "stale_observation"}
            if snapshot.sim_paused or snapshot.sim_in_replay:
                return {"ok": False, "error": "stale_observation"}
            try:
                if plan.skill_policy is None or plan.skill_policy["update"] != "replace":
                    raise ValueError("exception intervention requires a complete replacement skill policy")
                prepared, _ = self._prepare(plan)
            except (ValueError, RuntimeError) as exc:
                return {"ok": False, "error": "invalid_exception_policy", "detail": str(exc)}
            previous_response = (self._intervention or {}).get("initial_response")
            suspended = (self._intervention or {}).get("suspended_task") or {
                "description": task.description, "plan": self._active.to_dict(),
                "stage_id": self._stage_id, "generation": task.generation}
            result = JevControlRuntime.authorize_and_submit(self, prepared.objective, prepared,
                source="exception", expected_current_generation=expected_task_generation)
            if result.get("ok"):
                self._intervention = {"reason": reason, "evidence": list(evidence), "started_at_s": time.time(),
                                      "suspended_task": suspended, "automatic_resume": False}
                if initial_response or previous_response:
                    self._intervention["initial_response"] = copy.deepcopy(initial_response or previous_response)
                result.update(disposition="interrupted", intervention=copy.deepcopy(self._intervention))
                self._trace({"event": "exception_intervention", **result})
            return result

    def _validate_review(self, policy):
        if policy["initial_stage"] != self._stage_id:
            raise ValueError("review must start at the current stage")
        proposed = {s["id"]: s for s in policy["stages"]}
        # Protect remaining declared user targets and timed completion requirements.
        pending, remaining = [self._stage_id], set()
        previous = {s["id"]: s for s in self._active.skill_policy["stages"]}
        while pending:
            stage_id = pending.pop()
            if stage_id in remaining:
                continue
            remaining.add(stage_id)
            pending.extend(t["to"] for t in previous[stage_id]["transitions"])
        for stage_id in remaining:
            if stage_id not in proposed or proposed[stage_id]["transitions"] != previous[stage_id]["transitions"]:
                raise ValueError("review cannot change task stages or completion requirements")
        targets = self._active.skill_policy.get("user_targets", [])
        fixed_targets = [{"stage_id": s["id"], "skill": item["skill"], "param": p, "value": v}
                         for s in previous.values() for item in s["skills"] for p, v in item["params"].items()
                         if p in {"heading_deg", "altitude_ft", "airspeed_kts"}]
        for target in [*fixed_targets, *targets]:
            if target["stage_id"] not in remaining:
                continue
            item = next((s for s in proposed[target["stage_id"]]["skills"] if s["skill"] == target["skill"]), None)
            if item is None or item["params"].get(target["param"]) != target["value"]:
                raise ValueError("review cannot change an applied user target")
        policy["user_targets"] = [copy.deepcopy(t) for t in targets if t["stage_id"] in proposed]
        policy["request_id"] = self._active.skill_policy.get("request_id")
        policy["objective"] = self._active.skill_policy["objective"]

    def keep(self, raw, *, expected_task_generation=None, predecessor_plan_id=None,
             expected_stage_revision=None, **kwargs):
        with self._lock:
            validate_keep(raw)
            task = self.current_task()
            if task is None or task.generation != expected_task_generation:
                return {"ok": False, "error": "stale_task_generation"}
            if self._active is None or self._active.plan_id != predecessor_plan_id:
                return {"ok": False, "error": "stale_predecessor_plan"}
            if expected_stage_revision != self._stage_revision:
                return {"ok": False, "error": "stale_stage_revision"}
            self._review_after_s = raw["review_after_s"]
            self._started_monotonic = time.monotonic()
            self._replan_emitted = False
            self._review_deferred_until = time.monotonic() + min(SKILL_REVIEW_COOLDOWN_S, self._review_after_s)
            result = {"ok": True, "disposition": "kept", "plan_id": self._active.plan_id,
                      "stage_revision": self._stage_revision}
            self._trace({"event": "skill_review_keep", **result})
            return result

    def _install(self, goal):
        if goal.skill_policy is None:
            self._stage_id = None
            return super()._install(goal)
        first = next(s for s in goal.skill_policy["stages"] if s["id"] == goal.skill_policy["initial_stage"])
        same_stage = self._active is not None and self._active.skill_policy is not None and self._stage_id == first["id"]
        old_stage = self._stage() if same_stage else None
        preserve = same_stage and old_stage["skills"] == first["skills"] and old_stage["transitions"] == first["transitions"]
        preserved_holds = {}
        if same_stage:
            for i, transition in enumerate(first["transitions"]):
                for j, old_transition in enumerate(old_stage["transitions"]):
                    relevant = {c["skill"] for c in transition["all"] if "skill" in c}
                    unchanged = (all("skill" in c for c in transition["all"])
                                 and [s for s in old_stage["skills"] if s["skill"] in relevant]
                                 == [s for s in first["skills"] if s["skill"] in relevant])
                    if transition == old_transition and (unchanged or old_stage["skills"] == first["skills"]):
                        preserved_holds[i] = (self._stable_times.get(j, 0), j in self._conditions_held)
        continuing_airborne = (self._active is not None and self._effective_command is not None
                               and not self._manual_control
                               and not any(s["skill"] == "ground_track" for s in first["skills"]))
        if not self._amending and not continuing_airborne and not preserve:
            if self.mode == ControlRuntimeMode.ACTIVE:
                self.autopilot.release()
            if self.assist:
                self.assist.reset()
            self._manual_control = False
            self._effective_command = None
            self._config_applied.clear()
            self._power_skill = None
            self._departure_hold = None
            self._last_ap_attempt = float("-inf")
        JevControlRuntime._install(self, goal)
        self._review_after_s = goal.review_after_s
        self._review_deferred_until = 0.0
        if preserve:
            self._selected = copy.deepcopy(first)
            self._current_tactic = {"id": self._stage_id, "intent": first["intent"]}
            self._reason = "skill_running"
        else:
            self._enter_stage(goal.skill_policy["initial_stage"], "amend" if self._amending else "start")
            self._stable_times = {i: value[0] for i, value in preserved_holds.items()}
            self._conditions_held = {i for i, value in preserved_holds.items() if value[1]}

    def _enter_stage(self, stage_id, source):
        previous = self._stage_id
        self._stage_id = stage_id
        self._stage_revision += 1
        stage = self._stage()
        self._selected = copy.deepcopy(stage)
        self._current_tactic = {"id": stage_id, "intent": stage["intent"]}
        self._confirmed = False
        self._confirmation_started = None
        self._handoff_command = None
        self._skill_feedback = {}
        self._glide_stable_since = None
        if self.assist:
            self.assist.reset_glide()
        self._stable_times = {}
        self._conditions_held = set()
        self._stage_executed_at = None
        self._pending_transition = None
        self._reason = "skill_running"
        self._trace({"event": "skill_transition", "plan_id": self._active.plan_id, "from": previous,
                     "to": stage_id, "source": source, "skills": stage["skills"], "revision": self._stage_revision,
                     "request_id": self._active.skill_policy.get("request_id")})

    def _decide_once(self):
        with self._lock:
            if self._active is None or self._active.skill_policy is None:
                return super()._decide_once()
            goal, revision = self._active, self._stage_revision
            snapshot = self.read_state()
            if snapshot is None or snapshot.sim_paused or snapshot.sim_in_replay:
                return
            if not 0 <= time.time() - snapshot.timestamp_s <= self.max_state_age_s:
                return
            stage = self._stage()
            eligible = (transitions_ready(stage, snapshot, self._skill_feedback, self._stable_times)
                        if self._stage_executed_at is not None else [])
            candidates = {"continue": stage}
            candidates.update({s["id"]: s for s in goal.skill_policy["stages"] if s["id"] in eligible})
            candidates["review"] = {"intent": "Ask the LLM for a revised policy; continue current control."}
            state = {"task": self._authorization.description, "policy": goal.to_dict(), "stage": stage["id"],
                     "latest": self._state_values(snapshot), "navigation": build_navigation_context(snapshot),
                     "aircraft_systems": getattr(snapshot, "aircraft_systems", None),
                     "history": list(self._history), "summary": self.read_summary() if self.read_summary else None,
                     "feedback": self._feedback, "command": self._effective_command,
                     "confirmed": self._confirmed, "local_controller": self.assist.feedback if self.assist else None}
        started = time.monotonic()
        response = ({"answers": {"flight_skill": {"choice": eligible[0] if eligible else "continue", "confidence": None}}}
                    if self.decision_source == "reference" else self.client._choose(
                        "flight_skill", state, SELECTOR_PROMPT,
                        {k: json.dumps(v, ensure_ascii=False) for k, v in candidates.items()}))
        with self._lock:
            stale = (self._active is not goal or revision != self._stage_revision
                     or time.time() - snapshot.timestamp_s > self.max_state_age_s or self._stop_event.is_set())
            self._trace({"event": "skill_decision", "plan_id": goal.plan_id, "input": state,
                         "candidates": candidates, "response": response, "discarded": stale,
                         "source": self.decision_source})
            if stale:
                return
            answer = response["answers"]["flight_skill"]
            choice = answer["choice"]
            self._last_decision = {**answer, "stage_id": self._stage_id, "plan_id": goal.plan_id,
                                   "latency_ms": round((time.monotonic() - started) * 1000, 1)}
            self._emit("decision", "skill_selected", plan_id=goal.plan_id, task_id=self._task_id(),
                       details=self._last_decision)
            if choice == "review":
                if time.monotonic() >= self._review_deferred_until:
                    self._request_replan("skill_review_requested")
            elif choice in eligible:
                # Only the control tick advances stages, after fresh local validation.
                self._pending_transition = (revision, choice)
            elif choice != "continue":
                raise ValueError(f"invalid skill choice: {choice}")

    def _handoff(self, command, snapshot, dt):
        now = time.monotonic()
        if self._handoff_command is None:
            # Hold the requested AP setpoints still while waiting for measured acceptance.
            self._handoff_command = copy.deepcopy(command)
            self._confirmation_started = now
            self._last_ap_attempt = float("-inf")
        pending = self._handoff_command
        self._feedback = self.autopilot.read()
        self._ap_feedback_at = now
        self._feedback_error = None
        self._last_poll = now
        if self.autopilot.complete_handoff(pending, self._feedback):
            self._manual_control = False
            self._confirmed = True
            self._effective_command = pending
            self._handoff_command = None
            self.assist.integrals.pop("power", None)
            self._trace({"event": "autopilot_handoff", "status": "confirmed",
                         "plan_id": self._active.plan_id, "command": pending,
                         "feedback": self._feedback})
            return True
        self._confirmed = False
        hold = self._departure_hold
        if not self._feedback["servos_on"]:
            plan = self.assist.departure(snapshot, dt, stage="rotation",
                heading_deg=hold["lateral"]["params"]["heading_deg"],
                pitch_deg=hold.get("vertical", {}).get("params", {}).get(
                    "pitch_deg", self.assist.tuning.rotation_pitch_deg),
                throttle=hold["power"]["params"]["ratio"])
            result = self.write_action(plan)
            if not result.get("ok"):
                raise RuntimeError(f"Departure handoff hold failed: {result}")
        self.assist.phase = "ap_handoff_pending"
        self.assist.feedback["phase"] = self.assist.phase
        self._effective_command = pending
        self._reason = "ap_handoff_pending"
        if now - self._last_ap_attempt >= AP_RETRY_INTERVAL_S:
            self._last_ap_attempt = now
            self._last_write_result = self.autopilot.apply(pending, defer_handoff=True)
            self._trace({"event": "autopilot_handoff", "status": "pending",
                         "plan_id": self._active.plan_id, "command": pending,
                         "confirmation_errors": self.autopilot.confirmation_errors(pending, self._feedback),
                         "feedback": self._feedback, "result": self._last_write_result})
        return False

    def _execute_bundle(self, snapshot, dt):
        skills = {slot(s): s for s in self._stage()["skills"]}
        active = self.mode == ControlRuntimeMode.ACTIVE
        changes = {}
        for resource, key, param, scale in (("flaps", "set_flaps", "ratio", 100), ("brake", "parkbrake", "enabled", 1)):
            item = skills.get(resource)
            if item and self._config_applied.get(resource) != item:
                changes[key] = item["params"][param] * scale
        if changes:
            result = self.autopilot.configure(changes) if active else {"ok": True, "sent": False, "mode": "shadow"}
            self._trace({"event": "skill_configuration", "plan_id": self._active.plan_id,
                         "stage_id": self._stage_id, "request_id": self._active.skill_policy.get("request_id"),
                         "changes": changes, "result": result})
            if not result.get("ok"):
                raise RuntimeError(f"configuration write failed: {result}")
            for resource in ("flaps", "brake"):
                if resource in skills and self._config_applied.get(resource) != skills[resource]:
                    self._config_applied[resource] = copy.deepcopy(skills[resource])
                    self._config_written_at[resource] = snapshot.timestamp_s
        lateral, vertical, power = (skills.get(k) for k in ("lateral", "vertical", "power"))
        if power != self._power_skill:
            if active and power and (power["skill"] == "throttle_hold" or self.assist):
                self.autopilot.manual_power()
            if self.assist:
                self.assist.integrals.pop("power", None)
            self._power_skill = copy.deepcopy(power)
        if lateral and lateral["skill"] == "ground_track":
            self._departure_hold = copy.deepcopy(skills)
            agl = snapshot.radio_altitude_ft
            if not snapshot.on_ground_any and (agl is None or agl >= self.assist.tuning.handoff_agl_ft):
                self._request_replan("departure_handoff_stage_missing")
                return False
            if not self.assist.departing:
                self.assist.begin_departure(snapshot)
            phase = "rotation" if vertical else "takeoff_roll"
            plan = self.assist.departure(snapshot, dt, stage=phase,
                                        heading_deg=lateral["params"]["heading_deg"],
                                        pitch_deg=vertical["params"]["pitch_deg"] if vertical else None,
                                        throttle=power["params"]["ratio"])
            if active:
                if not self._manual_control:
                    self.autopilot.begin_takeoff()
                self._last_write_result = self.write_action(plan)
                if not self._last_write_result.get("ok"):
                    raise RuntimeError(f"departure write failed: {self._last_write_result}")
            self._manual_control = active
            self._effective_command = None
            self._confirmed = False
            return True
        command = {"lateral": "heading", "vertical": "vs", "targets": {}, "autothrottle": False, "configuration": {}}
        targets = command["targets"]
        if lateral:
            name, params = lateral["skill"], lateral["params"]
            command["lateral"] = {"heading_hold": "heading", "bank_hold": "roll", "nav_track": "nav"}[name]
            if name == "nav_track":
                if not self._nav_available(lateral, snapshot):
                    self._request_replan("navigation_source_unavailable")
                    return False
            else:
                targets["heading_magnetic_deg" if name == "heading_hold" else "roll_deg"] = next(iter(params.values()))
        if power and power["skill"] == "airspeed_hold":
            targets["airspeed_kts"] = power["params"]["airspeed_kts"]
            command["autothrottle"] = self.assist is None
        wanted_vs = snapshot.vertical_speed_fpm
        if vertical:
            name, params = vertical["skill"], vertical["params"]
            if name == "altitude_capture":
                targets["altitude_ft"] = params["altitude_ft"]
                command["max_vertical_speed_fpm"] = params["max_vs_fpm"]
                if self.assist:
                    command = self.assist.altitude(command, snapshot, dt)
                    wanted_vs = self.assist._wanted_vs
                else:
                    wanted_vs = params["max_vs_fpm"] * (1 if params["altitude_ft"] >= snapshot.altitude_ft else -1)
                    targets["vertical_speed_fpm"] = wanted_vs
            elif name == "vertical_speed":
                targets["vertical_speed_fpm"] = wanted_vs = params["rate_fpm"]
                command["capture_altitude"] = False
            elif name == "pitch_transition":
                command["vertical"], targets["pitch_deg"] = "pitch", params["pitch_deg"]
                command["capture_altitude"] = False
            elif name == "airspeed_hold":
                command["vertical"], targets["airspeed_kts"] = "flch", params["airspeed_kts"]
                command["capture_altitude"] = False
            elif name == "glide_airspeed":
                command = self.assist.glide(command, params["airspeed_kts"], snapshot, dt)
                wanted_vs = command["targets"]["vertical_speed_fpm"]
        if lateral and vertical:
            if active and self._manual_control and self._departure_hold:
                if not self._handoff(command, snapshot, dt):
                    return False
            now = time.monotonic()
            retry_due = active and not self._confirmed and now - self._last_ap_attempt >= AP_RETRY_INTERVAL_S
            if command != self._effective_command or retry_due:
                previous = self._effective_command
                mode_change = previous is None or any(command[k] != previous[k] for k in ("lateral", "vertical"))
                self._last_write_result = (self.autopilot.apply(command) if active else
                                           {"ok": True, "sent": False, "mode": "shadow"})
                if not self._last_write_result.get("ok"):
                    raise RuntimeError(f"autopilot write failed: {self._last_write_result}")
                if (previous is None or previous.get("vertical") != command["vertical"]
                        or previous.get("targets", {}).get("altitude_ft") != command["targets"].get("altitude_ft")):
                    self._command_written_at = now
                self._last_ap_attempt = now
                self._effective_command = command
                self._manual_control = False
                if mode_change:
                    self._confirmation_started = time.monotonic()
                    self._confirmed = False
                self._trace({"event": "autopilot_command", "plan_id": self._active.plan_id,
                             "stage_id": self._stage_id, "command": command, "result": self._last_write_result})
        if power:
            throttle = (power["params"]["ratio"] if power["skill"] == "throttle_hold" else
                        self.assist.power(power["params"]["airspeed_kts"], snapshot, dt, wanted_vs) if self.assist else None)
            if active and throttle is not None:
                self.autopilot.write_throttle(throttle)
        return True

    def _break_observation(self, reason, *, reset=True):
        self._last_observation_time = None
        self._last_sample_timestamp = None
        self._last_skill_tick = None
        if reset:
            self._glide_stable_since = None
            if self.assist:
                self.assist.reset_glide()
            if self._stable_times or self._conditions_held:
                self._trace({"event": "skill_hold_reset", "stage_id": self._stage_id, "reason": reason})
            self._stable_times.clear()
            self._conditions_held.clear()
        self._skill_feedback = {}

    def _update_skill_feedback(self, snapshot, now):
        feedback = {}
        active = self.mode == ControlRuntimeMode.ACTIVE
        for item in self._stage()["skills"]:
            name, params = item["skill"], item["params"]
            if name not in COMPLETION_STANDARDS:
                continue
            standards = COMPLETION_STANDARDS[name]
            reached = False
            if name == "glide_airspeed":
                target = params["airspeed_kts"]
                controller = self.assist.feedback if self.assist else {}
                rate = controller.get("speed_rate_kts_s")
                command = self._effective_command or {}
                fresh = self._stage_executed_at is not None and snapshot.timestamp_s > self._stage_executed_at
                in_band = (active and fresh and self._confirmed and not snapshot.on_ground_any
                           and command.get("capture_altitude") is False
                           and abs(snapshot.airspeed_kts - target) <= standards["airspeed_tolerance_kts"]
                           and abs(snapshot.roll_deg) <= standards["bank_limit_deg"]
                           and snapshot.vertical_speed_fpm < 0 and rate is not None
                           and abs(rate) <= standards["speed_rate_limit_kts_s"])
                if not in_band:
                    self._glide_stable_since = None
                elif self._glide_stable_since is None:
                    self._glide_stable_since = snapshot.flight_time_s
                stable_s = (snapshot.flight_time_s - self._glide_stable_since
                            if self._glide_stable_since is not None else 0)
                reached = in_band and stable_s >= standards["stable_for_s"]
                details = {"target_airspeed_kts": target, "actual_airspeed_kts": snapshot.airspeed_kts,
                           "vertical_speed_fpm": snapshot.vertical_speed_fpm, "roll_deg": snapshot.roll_deg,
                           "stable_s": stable_s, "autopilot_confirmed": self._confirmed}
            elif name == "set_flaps":
                actual = snapshot.actual_flap_ratio
                written = self._config_written_at.get("flaps", float("inf"))
                reached = (active and self._config_applied.get("flaps") == item
                           and snapshot.timestamp_s > written and isinstance(actual, (int, float))
                           and math.isfinite(actual) and abs(actual - params["ratio"]) <= standards["ratio_tolerance"])
                details = {"actual_ratio": actual, "target_ratio": params["ratio"]}
            else:
                target = params["altitude_ft"]
                ap = self._feedback or {}
                command = self._effective_command or {}
                fresh_ap = (not self._feedback_error and 0 <= now - self._ap_feedback_at <= self.max_state_age_s
                            and self._ap_feedback_at > self._command_written_at)
                held_altitude = ap.get("held_altitude_ft")
                selected_target = (self.assist.hold_target == target if self.assist else ap.get("altitude_ft") == target)
                target_hold = (fresh_ap and selected_target and ap.get("servos_on")
                               and int(ap.get("mode_bits", 0)) & ALT_HOLD
                               and command.get("targets", {}).get("altitude_ft") == target
                               and isinstance(held_altitude, (int, float)) and math.isfinite(held_altitude)
                               and abs(held_altitude - target) <= standards["altitude_tolerance_ft"])
                reached = bool(active and target_hold and math.isfinite(snapshot.altitude_ft)
                               and math.isfinite(snapshot.vertical_speed_fpm)
                               and abs(snapshot.altitude_ft - target) <= standards["altitude_tolerance_ft"]
                               and abs(snapshot.vertical_speed_fpm) <= standards["vertical_speed_tolerance_fpm"])
                details = {"actual_altitude_ft": snapshot.altitude_ft, "target_altitude_ft": target,
                           "vertical_speed_fpm": snapshot.vertical_speed_fpm, "target_hold_confirmed": bool(target_hold)}
            status = "target_reached" if reached else "waiting_confirmation"
            feedback[name] = {"status": status, **details, "observation_timestamp_s": snapshot.timestamp_s}
            if (self._skill_feedback.get(name) or {}).get("status") != status:
                self._trace({"event": "skill_feedback", "stage_id": self._stage_id,
                             "skill": name, **feedback[name]})
        self._skill_feedback = feedback

    def _ready_transitions(self, snapshot, dt):
        if self._stage_executed_at is None or snapshot.timestamp_s <= self._stage_executed_at:
            return []
        for i, transition in enumerate(self._stage()["transitions"]):
            matches = all(condition_matches(c, snapshot, self._skill_feedback) for c in transition["all"])
            previous = self._stable_times.get(i, 0)
            elapsed = previous + dt if matches and i in self._conditions_held else 0
            self._stable_times[i] = elapsed
            if matches:
                self._conditions_held.add(i)
            else:
                self._conditions_held.discard(i)
            if int(elapsed) != int(previous) or (not matches and previous):
                self._trace({"event": "skill_hold", "stage_id": self._stage_id, "to": transition["to"],
                             "elapsed_sim_s": elapsed, "required_sim_s": transition.get("stable_for_s", 0),
                             "conditions_met": matches})
        return transitions_ready(self._stage(), snapshot, self._skill_feedback, self._stable_times)

    def _tick(self, now_monotonic):
        with self._lock:
            try:
                self._tick_skills(now_monotonic)
            except AutopilotReadbackError as exc:
                self._break_observation("autopilot_readback_unavailable")
                first_failure = not self._feedback_error
                self._feedback_error = str(exc)
                self._confirmed = False
                self._last_poll = now_monotonic
                self._reason = "autopilot_readback_unavailable"
                if first_failure:
                    details = {"error": str(exc), "policy_retained": self._active is not None,
                               "autopilot_disconnect_sent": False}
                    self._trace({"event": "autopilot_readback_unavailable", **details})
                    self._emit("waiting", self._reason, plan_id=self._active.plan_id if self._active else None,
                               task_id=self._task_id(), details=details)

    def _tick_skills(self, now_monotonic):
        with self._lock:
            if self._active is None or self._active.skill_policy is None:
                return super()._tick(now_monotonic)
            if now_monotonic - self._last_poll >= MONITOR_INTERVAL_S:
                self._last_poll = now_monotonic
                self._feedback = self.autopilot.read()
                self._ap_feedback_at = now_monotonic
                if self._feedback_error:
                    self._trace({"event": "autopilot_readback_recovered", "plan_id": self._active.plan_id})
                    self._emit("running", "autopilot_readback_recovered", plan_id=self._active.plan_id,
                               task_id=self._task_id())
                    self._reason = "skill_running"
                self._feedback_error = None
                if self._effective_command and self.mode == ControlRuntimeMode.ACTIVE:
                    self._confirmed = self.autopilot.matches(self._effective_command, self._feedback)
            if self._feedback_error:
                return
            snapshot = self.read_state()
            if snapshot is None or not 0 <= time.time() - snapshot.timestamp_s <= self.max_state_age_s:
                self._reason = "observation_unavailable"
                self._break_observation(self._reason)
                return
            if snapshot.sim_in_replay:
                self._break_observation("replay")
                return
            if snapshot.sim_paused:
                self._break_observation("paused", reset=False)
                return
            observation = snapshot.flight_time_s
            valid_clock = isinstance(observation, (int, float)) and math.isfinite(observation)
            dt = 0 if self._last_observation_time is None or not valid_clock else observation - self._last_observation_time
            speed = snapshot.sim_speed_actual or 1
            interrupted = (dt < 0 or dt > self.max_state_age_s * max(1, speed)
                           or self._last_skill_tick is not None and now_monotonic - self._last_skill_tick > self.max_state_age_s
                           or self._last_sample_timestamp is not None
                           and not 0 <= snapshot.timestamp_s - self._last_sample_timestamp <= self.max_state_age_s)
            if interrupted or not valid_clock:
                self._break_observation("clock_discontinuity" if valid_clock else "simulation_clock_unavailable")
                dt = 0
            if self._last_sample_timestamp == snapshot.timestamp_s:
                return
            self._last_observation_time = observation
            self._last_sample_timestamp = snapshot.timestamp_s
            self._last_skill_tick = now_monotonic
            self._update_skill_feedback(snapshot, now_monotonic)
            ready = self._ready_transitions(snapshot, dt)
            chosen = (self._pending_transition[1] if self._pending_transition
                      and self._pending_transition[0] == self._stage_revision else None)
            if chosen in ready or len(ready) == 1 or ready and self.decision_source == "reference":
                self._enter_stage(chosen if chosen in ready else ready[0], "feedback_conditions_and_sim_hold")
            values = self._state_values(snapshot)
            if not self._history or snapshot.timestamp_s - self._history[-1]["timestamp_s"] >= MONITOR_INTERVAL_S:
                self._history.append(values)
            if self._execute_bundle(snapshot, clamp(dt or 1 / self.control_hz, 0.001, 0.25)):
                if self._stage_executed_at is None:
                    self._stage_executed_at = snapshot.timestamp_s
                    self._trace({"event": "skill_actions_executed", "stage_id": self._stage_id,
                                 "request_id": self._active.skill_policy.get("request_id"),
                                 "plan_id": self._active.plan_id, "mode": self.mode.value})
            if (self._effective_command and not self._confirmed and self._confirmation_started is not None
                    and time.monotonic() - self._confirmation_started > MODE_SETTLE_S):
                self._request_replan("autopilot_not_confirmed")
            if now_monotonic - self._started_monotonic >= self._review_after_s and self.decision_source == "jev":
                self._request_replan("skill_policy_review_due")
            self._log_adopted_command()
            self._log_feedback(now_monotonic, values)

    def cancel(self, reason, **kwargs):
        with self._lock:
            self._intervention = None
            self._stage_id = None
            self._stage_revision += 1
            self._config_applied.clear()
            self._power_skill = None
            self._departure_hold = None
            self._handoff_command = None
            self._stage_executed_at = None
            self._config_written_at.clear()
            self._break_observation("cancel")
            super().cancel(reason, **kwargs)
