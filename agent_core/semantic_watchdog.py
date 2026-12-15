from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from .jev_client import JevClient
from .interaction_domain import compact_model_context


ATTENTION_INSTRUCTIONS = (
    "Decide whether a NEW observation warrants involving the reasoning layer or notifying the user. "
    "Use measured trends, the task, execution outcomes and the previous notification. "
    "Temporal summary v2 contains past-relative timestamps, extrema and chronological segments. "
    "Check these before inferring change order; incomplete trajectories are not ordered evidence. "
    "quiet: stable routine progress, no new issue, missing evidence, or the same issue already reported. "
    "reason: a material new deviation, blocked progress, unexpected environment change or a consequential "
    "uncertainty that the user/reasoning layer should address. Do not invent thresholds or emergencies "
    "from missing values. A task already under strategy review is not a new notification by itself. "
    "A change in a sensor value alone does not imply a problem. Routine task progress and expected "
    "execution transitions belong to quiet. Repeated unavailable sensors are not new events. "
    "Compare previous_observation with current observations: loss of a working system or an active "
    "warning inconsistent with the task may need reasoning before the trajectory has visibly degraded. "
    "Ground inactivity alone is not a failure. Distinguish a warning indication from its inferred cause."
    " The reasoning layer can now suspend an infeasible task and execute available intervention skills. "
    "Use reason when a new loss of capability makes the current objective inappropriate, or an active "
    "intervention fails to improve the situation. A newly confirmed stable intervention or recovery can "
    "also warrant one user update. A previously spoken warning is NOT proof of corrective action. "
    "Routine tracking during an appropriate intervention and repeated confirmations remain quiet."
    " communicate: a timely contribution to collaboration, including a useful heads-up, a requested "
    "milestone, a clarification or a mismatch with the operator's standing supervision instructions. "
    "Choose it if speaking now would help, not simply because a goal exists. Consider the latest "
    "instruction, tolerance, duration, task phase, trend, corrective action and what was already said. "
    "Do not alert for being below an altitude still being climbed toward. Do not infer sustained "
    "deviation from a single measurement or from observations before a new instruction. "
    "communicate requests speech assessment only; reason is for a new issue requiring deeper "
    "assessment or a change to an existing execution strategy. A supervision brief never grants control."
    " Read communication.last_reply and recent_dialogue: a direct answer to the user counts as an "
    "already delivered notice. Do not repeat its advice just because fresh measurements differ. "
    "An ongoing correction is not a new issue on every tick; notify again for genuinely changed "
    "urgency or necessary action, not for each numerical update."
    " Topics describe a specific affected quantity or capability, not the whole mission. A new loss "
    "of control is not a repeat of an earlier tracking or performance issue. Use goal_comparisons "
    "as the authoritative numeric relation to a goal; phase names and old replies cannot reverse it."
)

TASK_ATTENTION_INSTRUCTIONS = (
    "Assess the standing supervision assignment independently of system faults and the execution task. "
    "The user may be controlling manually; no active agent control plan is required. "
    "Identify the desired end state from the latest instructions, compare current measurements "
    "and their direction with it, and assess whether a contribution is useful NOW. "
    "Approaching a requested transition without preparing for it, overshooting, moving away from "
    "the desired result, or a requested milestone can warrant assessment before a major deviation. "
    "The original movement direction is not a permanent objective after passing the target. "
    "Movement back toward the target is a correction, not automatically a new failure. "
    "Respect user-specified duration and tolerance; do not invent either. Check communication "
    "and recent_dialogue before asking to repeat advice. A routine fluctuation is not an escalation. "
    "Select review only if the reasoning layer should reassess or consider a useful new notice."
)

INITIAL_RESPONSE_INSTRUCTIONS = (
    " Initial-response options are authored policies, not diagnoses. Choose ONE best response using "
    "its when/effect/do_not_use/exit descriptions and the current task, systems and feedback. "
    "Selecting a control response executes it immediately and asks the LLM to assess in parallel. "
    "A notify response alerts without changing control. These are simulator trial candidates, not "
    "validated emergency checklists. An appropriate response already active belongs to quiet; do not "
    "switch to a weaker response merely because some of the same symptoms remain. Choose reason if "
    "the active response fails, recovery needs assessment, or no listed response fits. "
    "No extra confidence cutoff is applied. Neither normal bank during an intended turn nor normal "
    "flap travel is an execution fault. Compare commanded versus measured behavior and elapsed time."
)


def assess_attention(client, context, previous_notification=None, previous_observation=None, *, domain=None,
                     response_options=None):
    criteria = {
        "quiet": "No new material issue requiring reasoning or a user interruption.",
        "reason": "New measured evidence warrants reasoning and possibly communication.",
        "communicate": "An unsolicited contribution may help the partner with the current task; consider speaking, without changing control.",
        **(response_options or {}),
    }
    questions = {
        "attention": {"type": "choice", "instructions": ATTENTION_INSTRUCTIONS + (
            INITIAL_RESPONSE_INSTRUCTIONS if response_options else ""), "criteria": criteria},
        "urgency": {"type": "choice", "instructions": (
            "Assess the current urgency independently of whether a notice was already delivered. "
            "Compare with communication.topics and measured evidence. Ordinary target error is not "
            "critical. Newly lost control or another immediate severe danger is materially different "
            "from routine tracking even if it occurs during the same task. Do not diagnose from missing values."),
            "criteria": {"routine": "No active issue needing correction; routine progress or resolved issue.",
                         "caution": "An issue warrants attention, without immediate severe danger.",
                         "warning": "Prompt corrective action is warranted.",
                         "critical": "Immediate severe danger or loss of control needs an urgent response."}},
    }
    if (context.get("supervision") or {}).get("instructions"):
        questions["task_attention"] = {"type": "choice", "instructions": TASK_ATTENTION_INSTRUCTIONS,
            "criteria": {"quiet": "No useful new contribution now; routine progress, correction, or advice already communicated.",
                         "review": "The standing task needs attention or a timely transition/milestone notice; request assessment, not control."}}
    return client.ask({"supervision": context.get("supervision"),
                       "communication": context.get("communication"),
                       "recent_dialogue": context.get("recent_dialogue"),
                       "context": compact_model_context({key: value for key, value in context.items()
                           if key not in {"supervision", "communication", "recent_dialogue"}}),
                       "previous_notification": previous_notification,
                       "previous_observation": previous_observation,
                       "environment": ({"name": domain.name, "description": domain.description} if domain else None)}, questions)


class SemanticWatchdog:
    """Periodic semantic attention selection; cadence/cooldown do not classify events."""

    def __init__(self, *, read_context: Callable[[], dict[str, Any]], on_event: Callable,
                 log: Callable, client=None, poll_hz=0.5, cooldown_s=20.0, domain=None,
                 response_options=None, on_response=None):
        self.read_context, self.on_event, self.log = read_context, on_event, log
        self.domain = domain
        self.response_options, self.on_response = response_options, on_response
        self.client = client or JevClient()
        self.period_s = 1.0 / poll_hz
        self.cooldown_s = cooldown_s
        self._stop = threading.Event()
        self._thread = None
        self._previous = None
        self._previous_observation = None
        self._pending = threading.Event()
        self._last_notified = float("-inf")
        self._dispatch_lock = threading.Lock()
        self._pending_event = None
        self._deferred = None
        self._last_review_key = None
        self._notice_times = {}

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="semantic_watchdog")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.client.timeout_s + 1)
        self.client.close()

    def _run(self):
        while not self._stop.wait(self.period_s):
            try:
                self.tick()
            except Exception as exc:
                self.log(f"[jev_attention_error] {type(exc).__name__}: {exc}")

    def tick(self):
        # Only the slow assessment is serialized. Sensing and first responses keep running.
        context = self.read_context()
        latest = context.get("latest") or {}
        if not context.get("available") or latest.get("sim_paused") or latest.get("sim_in_replay"):
            return
        with self._dispatch_lock:
            deferred = self._deferred if not self._pending.is_set() else None
            if deferred is not None:
                self._deferred = None
        if deferred is not None:
            # Only an already-applied first response needs deferred review; refresh its evidence.
            old = deferred["context"]
            result = deferred.get("initial_response") or {}
            same_task = ((context.get("control") or {}).get("task") or {}).get("generation") == (
                ((old.get("control") or {}).get("task") or {}).get("generation"))
            same_supervision = (context.get("supervision") or {}).get("revision", 0) == (
                (old.get("supervision") or {}).get("revision", 0))
            active = (context.get("control") or {}).get("active_plan") or {}
            same_response = (result["plan_id"] == active.get("plan_id")
                             if result.get("plan_id") else same_task)
            if same_supervision and same_response:
                self._dispatch(dict(deferred, context=context, timestamp_s=time.time(),
                                    previous_notification=self._previous,
                                    previous_observation=self._previous_observation))
        started = time.monotonic()
        previous = self._previous_observation
        options = self.response_options(context) if self.response_options else {}
        response = assess_attention(self.client, context, self._previous, previous, domain=self.domain,
                                    response_options=options)
        self._previous_observation = {"timestamp_s": time.time(), "latest": context.get("latest")}
        answer = response["answers"]["attention"]
        task_attention = response["answers"].get("task_attention")
        urgency = response["answers"].get("urgency", {}).get("choice", "routine")
        if answer["choice"] == "quiet" and task_attention and task_attention["choice"] == "review":
            answer = dict(task_attention, choice="communicate", source="task_attention", attention_choice="quiet")
        if answer["choice"] in {"quiet", "communicate"} and urgency == "critical":
            answer = dict(answer, choice="reason", source="urgency", attention_choice=answer["choice"])
        self.log("[jev_attention] " + json.dumps(dict(answer, timestamp_s=time.time(),
            task_attention=task_attention, urgency=urgency,
            observation_timestamp_s=(context.get("latest") or {}).get("timestamp_s"),
            latency_ms=round((time.monotonic() - started) * 1000, 1))))
        choice = answer["choice"]
        if choice == "quiet":
            return
        if choice not in {"reason", "communicate"} and choice not in options:
            raise ValueError("unknown initial response selection")
        event = {"context": context, "decision": answer, "timestamp_s": time.time(),
                 "previous_notification": self._previous, "previous_observation": previous,
                 "task_attention": task_attention, "urgency": urgency}
        changed = False
        if choice in options and self.on_response:
            notice = options[choice]["kind"] == "notify"
            if notice and time.monotonic() - self._notice_times.get(choice, float("-inf")) < self.cooldown_s:
                return
            event["initial_response"] = self.on_response(choice, event)
            result = event["initial_response"]
            changed = bool(result.get("ok") and not result.get("deduped"))
            if notice and changed:
                self._notice_times[choice] = time.monotonic()
            if result.get("deduped"):
                return
        control = context.get("control") or {}
        event["review_key"] = [choice, (control.get("task") or {}).get("generation"),
                               (context.get("supervision") or {}).get("revision", 0), urgency]
        if (choice != "communicate" and not changed and event["review_key"] == self._last_review_key
                and time.monotonic() - self._last_notified < self.cooldown_s):
            return
        self.log("[semantic_attention_evidence] " + json.dumps(event, ensure_ascii=False))
        self._dispatch(event)

    def _dispatch(self, event):
        with self._dispatch_lock:
            if self._pending.is_set():
                # Normal attention is reassessed next tick, never replayed after a conversation.
                if (event.get("initial_response") or {}).get("ok"):
                    self._deferred = event
                return
            self._pending.set()
            self._pending_event = event
        try:
            if self.on_event(event) is False:
                self.complete_notification(event, notified=False)
        except Exception:
            self.complete_notification(event, notified=False)
            raise

    def complete_notification(self, event, *, notified, reviewed=False):
        # A busy user turn or failed LLM request is not a delivered alert; retry on a fresh observation.
        with self._dispatch_lock:
            if event is not self._pending_event:
                return
            if notified:
                context = event["context"]
                self._previous = {"timestamp_s": event["timestamp_s"], "decision": event["decision"],
                                  "message": event.get("spoken_message"), "notified": notified,
                                  "latest": context.get("latest"),
                                  "task": ((context.get("control") or {}).get("task") or {}).get("description")}
            if notified or reviewed:
                self._last_notified = time.monotonic()
                self._last_review_key = event.get("review_key")
            elif self._deferred is None and (event.get("initial_response") or {}).get("ok"):
                self._deferred = event
            self._pending_event = None
            self._pending.clear()
