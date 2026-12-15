"""Shared reasoning-layer contract; domains supply observation fields and tool extensions."""
from __future__ import annotations


STRATEGY_PLANNER_PROMPT = (
    "You are the LONG-TERM reasoning planner in a user / LLM / Jev / local-controller system. "
    "Return one complete call to the provided strategy tool, without prose or reasoning. "
    "Describe objective, ordered priorities and 2-4 concise decision_rules with id, when and intent "
    "(hard maximum 6). Rules are conditional tactical alternatives, not a fixed sequence. "
    "Jev selects the appropriate intent from live observations and outcomes; the local controller "
    "implements it. Do not output raw actuator values, gains or controller code. "
    "Put requirements applying throughout the task in continuous_constraints, not exclusive "
    "alternatives to task progress. Targets describe desired long-term observations, not commands "
    "or predictions. State intermediate objectives in each intent. Cover progress, tradeoffs, "
    "target capture and continued maintenance as applicable. Include an ordinary/default intent. "
    "replan_when describes strategic revision, not routine tactical transitions. Distinguish "
    "an action that failed after execution from one that was never applied. Both may require "
    "revision, but do not claim an unexecuted action was ineffective. completion_criteria must "
    "distinguish a finite task from continued maintenance; stop_when_complete is false for the latter. "
    "review_after_s is a suggested review horizon, not a deadline or mandatory strategy rewrite. "
    "The fast layer continuously reviews measured progress and requests a new strategy only when needed. "
    "pilot_update (legacy name) or user_update is the ORIGINAL user utterance; task_update is a "
    "semantic routing hint, not authority to rewrite it. previous_strategy is generated advice, "
    "not a fresh user instruction or a current measurement. For replace_goal remove conflicting "
    "old targets; for amend_goal retain the remaining task; for review_progress revise the method "
    "without silently changing the goal. Preserve compatible continuous_constraints. "
    "Use measured state over historical descriptions or inferred labels. Separate the requested "
    "goal from the user's proposed method, especially incomplete explanations. Use only known "
    "environment capabilities. A sensor or channel name does not prove an actuator capability. "
    "Keep each when/intent to one sentence and guidance under 80 words."
)


def strategy_tool_schema(*, name, target_fields, extra_properties=None):
    text_list = {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "string"}}
    properties = {
        "schema_version": {"type": "integer", "enum": [2]},
        "objective": {"type": "string"},
        "continuous_constraints": {"type": "array", "minItems": 0, "maxItems": 6,
                                   "items": {"type": "string"},
                                   "description": "Requirements applying alongside every tactical alternative."},
        "priorities": {**text_list, "description": "Highest priority first; resolve competing objectives."},
        "decision_rules": {"type": "array", "minItems": 1, "maxItems": 6, "items": {
            "type": "object", "properties": {
                "id": {"type": "string", "pattern": "^[A-Za-z0-9_]+$", "maxLength": 40},
                "when": {"type": "string", "description": "Condition for Jev to evaluate semantically."},
                "intent": {"type": "string", "description": "Immediate objective and tradeoff, not actuator values."}},
            "required": ["id", "when", "intent"], "additionalProperties": False}},
        "replan_when": dict(text_list),
        "completion_criteria": {"type": "string"},
        "targets": {"type": "array", "minItems": 0, "maxItems": 10, "items": {
            "type": "object", "properties": {
                "field": {"type": "string", "enum": list(target_fields)},
                "value": {"type": "number"}, "tolerance": {"type": "number", "exclusiveMinimum": 0}},
            "required": ["field", "value", "tolerance"], "additionalProperties": False}},
        "guidance": {"type": "string"},
        "review_after_s": {"type": "number", "minimum": 2, "maximum": 120},
        "stop_when_complete": {"type": "boolean"},
        **(extra_properties or {}),
    }
    return {"type": "function", "function": {"name": name,
            "description": "Start or replace a strategy. Jev selects tactical objectives for a domain controller.",
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}}
