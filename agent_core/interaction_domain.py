from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def compact_model_context(context: dict[str, Any]) -> dict[str, Any]:
    """Remove duplicated execution artifacts, not live observations or task requirements."""
    result = dict(context)
    control = context.get("control")
    if isinstance(control, dict):
        control = {k: v for k, v in control.items()
                   if k not in {"active_artifact", "last_event", "trace_path", "recent_decisions"}}
        task = control.get("task")
        if isinstance(task, dict):
            control["task"] = {k: v for k, v in task.items() if k not in {"previous_plan", "previous_strategy"}}
        decision = control.get("last_decision")
        if isinstance(decision, dict):
            control["last_decision"] = {k: v for k, v in decision.items() if k != "observed_state"}
        result["control"] = control
    profile = context.get("aircraft_profile")
    if isinstance(profile, dict):
        result["aircraft_profile"] = {k: v for k, v in profile.items() if k != "reactive_policy"}
    return result


@dataclass(frozen=True)
class InteractionDomain:
    """Environment vocabulary, not an intent classifier or a control policy."""

    name: str
    description: str
    readout_fields: dict[str, str]
    context_groups: dict[str, tuple[str, ...]]
    planning_groups: tuple[str, ...] = ()

    def filter_context(self, context: dict[str, Any], groups: tuple[str, ...], *, planning=False):
        selected = set(groups)
        if planning:
            selected.update(self.planning_groups)
        keep = {"available", "error", "control", "supervision", "goal_comparisons"}
        for group in selected:
            keep.update(self.context_groups.get(group, ()))
        return compact_model_context({key: value for key, value in context.items() if key in keep})


INTERACTION_PROMPT = (
    "You are a collaborative agent in the environment described by environment_context. "
    "The user defines goals, the reasoning layer plans, and the fast semantic layer routes "
    "requests and selects tactical objectives for an environment-specific controller. "
    "Use measured observations, recent trends, the active task and user dialogue. "
    "A question, negated request or hypothetical is not an instruction to act. "
    "A measurement is not a judgement; use reasoning for explanations or adequacy questions. "
    "For a plan question, explain control.active_plan starting at control.skill_stage, including remaining "
    "transitions and hold conditions. Use skill_feedback and transition_holds to distinguish executed, "
    "waiting and completed steps. Accepted executable parameters override old dialogue or prose intents. "
    "Do not substitute measured state for a requested plan explanation, or invent a plan if none is active. "
    "control.intervention records an exception and the suspended original task. Explain the distinction "
    "between the intervention now executing and the original goal, which has not been achieved or resumed. "
    "Inferred labels and previous generated plans cannot override the user's latest request. "
    "Keep user goals distinct from proposed methods and from observed execution results. "
    "goal_comparisons contains computed current-versus-target numeric relations. Respect those "
    "relations in explanations and advice; they do not by themselves prove task completion. "
    "Unavailable observations are unknown, not zero or evidence of success. "
    "Temporal summary v2 uses past-relative seconds, timed extrema and chronological segments. "
    "Read segment order, not just net delta; an equal start/end can conceal a reversal. "
    "Do not infer missing trajectories, causality or a fault from a trend alone. "
    "The reply and overlay are only for the user: answer questions, acknowledge requested actions, "
    "or report meaningful outcomes/problems. Do not narrate internal strategy generation, routing, "
    "model handoffs or periodic plan updates; those belong in execution logs. "
    "Return one JSON object: {\"reply\":\"answer to the user\",\"overlay\":\"short display text\"}. "
    "Both fields are strings, not lists or nested objects. reply MUST be nonempty for a user turn, "
    "including confirmations; the silence rule for background updates does not apply here. "
    "If execution is not available in this reply path, do not claim to have submitted a new plan. "
    "No analysis or Markdown. "
    "Reply in the user's configured language, at most two short sentences."
)
