from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .interaction_domain import InteractionDomain, compact_model_context
from .jev_client import JevClient
from .utterance_analysis import UtteranceAct, UtteranceAnalysis


MAX_HISTORY_MESSAGES = 8
ROUTES = {
    "state_readout": "Only read present measured environment facts/instruments. Not the agent's plan, targets, remaining steps or intentions. No explanation, comparison, diagnosis or control change.",
    "control_task": "Ask the agent to execute, resume or change its own control task. A goal for the human to execute under supervision is NOT a control task.",
    "supervise": "Set or amend a standing observation/reporting assignment, not a one-off readout. The agent watches and speaks; existing control authority does not change.",
    "handover_and_supervise": "The user will operate and explicitly asks the agent to watch or advise instead of operating. Relinquish agent execution and remember the observation assignment.",
    "end_supervision": "Stop monitoring a previously stated goal or end its reminders. Does not stop background awareness of unrelated anomalies or cancel control.",
    "task_feedback": "The user reports progress or a mismatch between promised and actual outcomes, without specifying a new goal or method.",
    "cancel_control": "Stop the agent's execution, relinquish control, or let the user take over. This is an actual stop/handover instruction, never an information request or a negated stop.",
    "reasoning": "Describe or explain the agent's current plan, targets, remaining steps or intentions; explanation, diagnosis, advice, comparison, hypothetical scenario, or conversation requiring an LLM reply. No execution just because a plan is mentioned.",
    "acknowledge": "Only a social acknowledgement/thanks, with no instruction, approval to execute/resume, or task feedback. A short acknowledgement suffices.",
    "clarify": "The request is incomplete or ambiguous even with history. Ask what information or action is intended.",
}
TASK_UPDATES = {
    "replace_goal": "Replace the PRIMARY objective, destination or activity. Not merely a speed, precision or execution-parameter change within the same objective.",
    "amend_goal": "Keep the SAME primary objective/destination/activity while modifying speed, constraints, coordination or method. This includes small parameter adjustments.",
    "review_progress": "Report an outcome or deviation; reconsider the strategy while retaining the user's goal.",
    "none": "No control-task update: a readout, explanation, acknowledgement, cancellation or unclear request.",
}
ROUTE_INSTRUCTIONS = (
    "Route the actual meaning of the user's latest utterance using dialogue and current task. "
    "Do not match words in isolation. Resolve references and distinguish questions, suggestions, "
    "negation, reported events and actual requests. Readout is ONLY for measured present facts; "
    "Questions about adequacy, consequences or explanations require reasoning even when naming a measurement. "
    "Reporting the CURRENT PLAN or intended target is reasoning, not a sensor readout or a request to replan. "
    "For example, 'report our plan' asks the LLM to explain the accepted task; 'report our altitude' asks "
    "for a measurement. The reporting verb alone never determines the route. "
    "Distinguish asking WHETHER a plan is active (reasoning) from CONFIRMING that it should execute "
    "or resume (control_task), even if the target is unchanged or the user repeats an earlier instruction. "
    "For example, 'Yes, resume the previous plan' authorizes execution; 'Have you resumed it?' asks "
    "for information. Resolve a short approval against the preceding assistant proposal, not as mere thanks. "
    "A new execution requirement is control_task; a reported outcome mismatch is task_feedback. "
    "Resolve who is acting. 'I will fly; watch our goal and tell me if needed' is handover_and_supervise, "
    "even if it mentions an altitude or speed. Updating the goal I am monitoring is supervise, "
    "unless the user actually asks me to control. Ending reminders is end_supervision. A mixed readout "
    "and actual task update is control_task, with the requested measurement retained separately. "
    "Negated or hypothetical actions are not commands. Do not classify a complete explanatory question as unclear. "
    "Choose one route. Other questions in this request independently select readout fields and "
    "relevant context; they cannot see your route answer."
)


@dataclass(frozen=True)
class JevRoutingDecision:
    route: str
    state_fields: tuple[str, ...] = ()
    context_groups: tuple[str, ...] = ()
    history: tuple[dict[str, str], ...] = ()
    history_indices: tuple[int, ...] = ()
    confidence: float | None = None
    latency_ms: float = 0.0
    source: str = "jev"
    error: str | None = None
    task_update: str = "unspecified"
    task_update_confidence: float | None = None
    field_confidences: tuple[tuple[str, float | None], ...] = ()
    domain: InteractionDomain | None = None
    proposed_route: str | None = None
    proposed_task_update: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"route": self.route, "state_fields": list(self.state_fields),
                "context_groups": list(self.context_groups), "history_indices": list(self.history_indices),
                "confidence": self.confidence, "latency_ms": self.latency_ms,
                "source": self.source, "error": self.error, "task_update": self.task_update,
                "task_update_confidence": self.task_update_confidence,
                "field_confidences": dict(self.field_confidences),
                "domain": self.domain.name if self.domain else None,
                "proposed_route": self.proposed_route, "proposed_task_update": self.proposed_task_update}

    def analysis(self, prompt: str, *, active_task: bool) -> UtteranceAnalysis:
        act = {
            "state_readout": UtteranceAct.STATE_QUERY,
            "control_task": UtteranceAct.CONTROL_UPDATE if active_task else UtteranceAct.CONTROL_REQUEST,
            "task_feedback": UtteranceAct.CONTROL_UPDATE if active_task else UtteranceAct.EXPLANATION,
            "cancel_control": UtteranceAct.CANCEL,
            "reasoning": UtteranceAct.EXPLANATION,
        }.get(self.route, UtteranceAct.OTHER)
        return UtteranceAnalysis(prompt.strip(), frozenset({act}), state_fields=self.state_fields,
                                 confidence=self.confidence or 0.0)

    def filter_context(self, context: dict[str, Any], *, planning: bool = False) -> dict[str, Any]:
        if self.domain is None:
            return dict(context)
        groups = self.context_groups if self.source == "jev" else tuple(self.domain.context_groups)
        return self.domain.filter_context(context, groups, planning=planning)


class JevInteractionRouter:
    """One semantic routing call per user turn, separate from the control decision loop."""

    def __init__(self, client: JevClient | None = None, *, domain: InteractionDomain):
        self.client = client or JevClient()
        self.domain = domain

    def close(self) -> None:
        self.client.close()

    def route(self, prompt: str, context: dict[str, Any], history: list[dict[str, str]]) -> JevRoutingDecision:
        context = compact_model_context(context)
        messages = list(history)
        if messages and messages[-1].get("role") == "user" and messages[-1].get("content") == prompt:
            messages.pop()
        messages = messages[-MAX_HISTORY_MESSAGES:]
        groups = {name: {key: context[key] for key in keys if key in context}
                  for name, keys in self.domain.context_groups.items()}
        questions = {"route": {"type": "choice", "instructions": ROUTE_INSTRUCTIONS, "criteria": ROUTES}}
        questions["task_update"] = {
            "type": "choice", "criteria": TASK_UPDATES,
            "instructions": (
                "Classify how this utterance relates to the active task, independently of route selection. "
                "A replacement target supersedes conflicting old goals, not compatible ongoing requirements. "
                "For a standing monitoring assignment, use amend_goal for a partial revision and replace_goal for a new assignment. "
                "A coordination correction usually amends the task; a measured outcome is progress feedback. "
                "First identify the primary objective. Do not treat a changed execution parameter as a "
                "replacement objective when the user explicitly retains the task or destination. "
                "This is a semantic hint for the planner, not authority to rewrite the user's words."
            ),
        }
        for name, description in self.domain.readout_fields.items():
            questions[f"field_{name}"] = self._include_question(
                f"Does the user request this present fact: {description}? Resolve references using dialogue. "
                "Select only actually requested facts, not every related measurement. For a general state "
                "readout choose a summary field if the domain provides one, not every individual field. "
                "An individual measurement question does not request the broad summary as well. "
                "Questions about the agent's plan, intended targets or next steps do not request sensor readings.")
            questions[f"field_{name}"]["criteria"] = {
                "include": "The user explicitly asks for this fact, directly or by a resolved reference.",
                "omit": "This fact is not requested; being related to the topic is not enough."}
        for name in self.domain.context_groups:
            questions[f"context_{name}"] = self._include_question(
                f"Is context group '{name}' relevant to responding or planning for this utterance, "
                "including its implications for the active task? Keep useful evidence; omit unrelated context.")
        for index in range(len(messages)):
            questions[f"history_{index}"] = self._include_question(
                f"Is dialogue message {index} needed to resolve references, retain earlier instructions, "
                "or answer this utterance? Retain linked context, not unrelated conversation.")
        state = {"utterance": prompt, "dialogue": messages, "context_groups": groups,
                 "environment": {"name": self.domain.name, "description": self.domain.description},
                 "active_control": context.get("control"), "supervision": context.get("supervision"),
                 "available": context.get("available"), "error": context.get("error")}
        started = time.monotonic()
        try:
            result = self.client.ask(state, questions)
            answers = result["answers"]
            route = answers["route"]["choice"]
            fields = tuple(name for name in self.domain.readout_fields if answers[f"field_{name}"]["choice"] == "include")
            field_confidences = tuple((name, answers[f"field_{name}"].get("confidence")) for name in fields)
            selected_groups = tuple(name for name in self.domain.context_groups if answers[f"context_{name}"]["choice"] == "include")
            indices = tuple(i for i in range(len(messages)) if answers[f"history_{i}"]["choice"] == "include")
            task_update = answers["task_update"]["choice"]
            if route in {"control_task", "task_feedback"}:
                # Preserve the last pilot turn even when optional history is filtered out.
                last_pilot = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), None)
                if last_pilot is not None:
                    indices = tuple(sorted(set(indices) | {last_pilot}))
            elif route not in {"supervise", "handover_and_supervise"}:
                task_update = "none"
            confidence = answers["route"].get("confidence")
            update_confidence = answers["task_update"].get("confidence") if route in {"control_task", "task_feedback"} else None
            missing_readout = route == "state_readout" and not fields
            if missing_readout:
                return JevRoutingDecision("reasoning", history=tuple(messages), confidence=confidence,
                    source="llm_fallback", error="missing_readout_fields",
                    domain=self.domain, field_confidences=field_confidences,
                    task_update_confidence=update_confidence, proposed_route=route, proposed_task_update=task_update,
                    latency_ms=round((time.monotonic() - started) * 1000, 1))
            return JevRoutingDecision(route, fields, selected_groups, tuple(messages[i] for i in indices),
                                      indices, answers["route"].get("confidence"),
                                      round((time.monotonic() - started) * 1000, 1), task_update=task_update,
                                      task_update_confidence=update_confidence,
                                      field_confidences=field_confidences,
                                      domain=self.domain)
        except Exception as exc:
            # An unavailable semantic router delegates to the LLM, never to keyword rules.
            return JevRoutingDecision("reasoning", history=tuple(messages), source="llm_fallback",
                                      latency_ms=round((time.monotonic() - started) * 1000, 1),
                                      error=f"{type(exc).__name__}: {exc}", domain=self.domain)

    @staticmethod
    def _include_question(instructions: str) -> dict[str, Any]:
        return {"type": "choice", "instructions": instructions,
                "criteria": {"include": "Requested or relevant", "omit": "Not requested or unrelated"}}
