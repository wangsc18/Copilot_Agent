from __future__ import annotations

import itertools
import math
import uuid
from dataclasses import dataclass, field
from typing import Any

from .jev_client import JevClient as SemanticJevClient
from .strategy_planning import STRATEGY_PLANNER_PROMPT, strategy_tool_schema

from .control_sequence import CONTROL_CHANNELS, validate_control_vector


TARGET_FIELDS = (
    "altitude_ft", "airspeed_kts", "ground_speed_kts", "vertical_speed_fpm",
    "pitch_deg", "roll_deg", "heading_true_deg", "heading_magnetic_deg",
    "sideslip_deg", "nav1_lateral_deviation_dots", "nav1_vertical_deviation_dots",
    "nav2_lateral_deviation_dots", "nav2_vertical_deviation_dots",
    "gps1_lateral_deviation_dots", "gps1_vertical_deviation_dots",
)
CONFIG_RANGES = {"set_speedbrake": (-50, 150), "set_flaps": (0, 100), "set_gear": (0, 1), "parkbrake": (0, 1)}
MAX_DECISION_RULES = 6
JEV_INSTRUCTIONS = (
    "Select ONE complete simultaneous control vector to implement selected_tactic using the latest state, "
    "recent history, current controls and recent action outcomes. There is no PID or autopilot "
    "behind the selected tactic either: YOU decide how to coordinate the controls. Respect the "
    "strategy's ordered priorities; its targets are longer-term references, not simultaneous "
    "instantaneous setpoints. The chosen intent can temporarily trade progress on one target for "
    "another. Choose the best available immediate action, including holding the current controls "
    "when appropriate. Strategy review is separate and does not excuse omitting a control choice. "
    "The channel_order defines each vector. Values are integer hundredths "
    "except binary gear and parkbrake. Pitch/roll/rudder are sustained stick/pedal positions, NOT "
    "attitude angles or angular rates; positive logical pitch is aft/nose-up, positive roll is "
    "right-wing-down and positive rudder is right yaw. Holding aft stick does not hold a pitch angle. "
    "Use angular rates and recent responses to anticipate overshoot; coordinate all axes and power. "
    "Controls are absolute: a chosen delta was already applied ONCE to base_vector. Each vector "
    "is held until replaced, at most max_hold_s; consider observation/network delay. Throttle 100 "
    "is full, 0 is idle; gear/parkbrake 1 means down/set. Missing or invalid navigation signals "
    "are unavailable, not centered. Goal targets are desired states, not proven predictions. "
    "The options include fine adjustments, absolute idle/full throttle and centered primary axes. "
    "Select absolute full throttle when that is the chosen intent; do not mistake a small increase "
    "for full throttle. Idle/full commands preserve primary axes and do not create a flight controller. "
    "Finite task completion is decided by the tactic selector, not by dropping stabilization here. "
    "Phase labels cannot override the pilot task or measurements. "
    "Continuous_constraints apply alongside EVERY selected tactic, not only when a separate "
    "stabilization intent is chosen."
)
GOAL_PLANNER_PROMPT = STRATEGY_PLANNER_PROMPT + (
    " Environment: X-Plane collaborative flight simulation. Use execute_jev_goal, schema_version=2. "
    "altitude_ft is MSL feet, speeds are knots, vertical speed is feet/minute, angles are degrees. "
    "Distinguish magnetic and true heading. Aircraft capabilities come from aircraft_profile. "
    "Navigation indications with false or unknown validity are unavailable, not centered. "
    "Include lateral coordination when the requested task implies straight flight. "
    "configuration_options is an optional list of up to two sparse configuration alternatives: "
    "set_speedbrake [-50,150], set_flaps [0,100], set_gear and parkbrake 0/1. "
    "Use [] to preserve configuration; do not infer retractable gear from a gear position reading."
)


@dataclass(frozen=True)
class JevGoal:
    objective: str
    targets: tuple[dict[str, Any], ...]
    guidance: str
    review_after_s: float
    stop_when_complete: bool
    configuration_options: tuple[dict[str, int], ...]
    priorities: tuple[str, ...]
    decision_rules: tuple[dict[str, str], ...]
    replan_when: tuple[str, ...]
    completion_criteria: str
    plan_id: str = field(default_factory=lambda: "jev-" + uuid.uuid4().hex[:12])
    continuous_constraints: tuple[str, ...] = ()
    skill_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.skill_policy is not None:
            return {**self.skill_policy, "plan_id": self.plan_id}
        return {"schema_version": 2, "plan_id": self.plan_id, "objective": self.objective,
                "targets": list(self.targets), "guidance": self.guidance,
                "priorities": list(self.priorities), "decision_rules": list(self.decision_rules),
                "replan_when": list(self.replan_when), "completion_criteria": self.completion_criteria,
                "review_after_s": self.review_after_s, "stop_when_complete": self.stop_when_complete,
                "configuration_options": list(self.configuration_options),
                "continuous_constraints": list(self.continuous_constraints)}


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def parse_jev_goal(raw: dict[str, Any]) -> JevGoal:
    if raw.get("schema_version") == 3:
        from .flight_skills import parse_policy
        policy = parse_policy(raw)
        return JevGoal(policy["objective"], (), "Atomic skill composition", policy["review_after_s"],
                       False, (), (), (), (), "Persistent until updated or cancelled.", skill_policy=policy)
    if type(raw.get("schema_version")) is not int or raw["schema_version"] not in (1, 2):
        raise ValueError("schema_version must be 1 or 2")
    for name, limit in (("objective", 500), ("guidance", 3000)):
        if not isinstance(raw.get(name), str) or not 1 <= len(raw[name].strip()) <= limit:
            raise ValueError(f"{name} must contain 1-{limit} characters")
    targets = raw.get("targets")
    if not isinstance(targets, list) or not 0 <= len(targets) <= 10:
        raise ValueError("targets must contain 0-10 state targets")
    cleaned = []
    seen = set()
    for target in targets:
        if not isinstance(target, dict) or target.get("field") not in TARGET_FIELDS:
            raise ValueError("unsupported target field")
        name = target["field"]
        if name in seen:
            raise ValueError(f"duplicate target: {name}")
        seen.add(name)
        value = _number(target.get("value"), name)
        tolerance = _number(target.get("tolerance"), "tolerance")
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        cleaned.append({"field": name, "value": value, "tolerance": tolerance})
    review = _number(raw.get("review_after_s"), "review_after_s")
    if not 2 <= review <= 120:
        raise ValueError("review_after_s must be within [2,120]")
    if type(raw.get("stop_when_complete")) is not bool:
        raise ValueError("stop_when_complete must be boolean")
    options = raw.get("configuration_options", [])
    if not isinstance(options, list) or len(options) > 2:
        raise ValueError("configuration_options accepts at most two alternatives")
    for option in options:
        if not isinstance(option, dict) or not option:
            raise ValueError("configuration alternative must be a nonempty object")
        for name, value in option.items():
            if name not in CONFIG_RANGES or type(value) is not int:
                raise ValueError("invalid configuration channel or noninteger value")
            low, high = CONFIG_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"{name} outside [{low},{high}]")
    if raw["schema_version"] == 1:
        priorities = (raw["objective"].strip(),)
        rules = ({"id": "follow_guidance", "when": "While the task is ongoing.",
                  "intent": raw["guidance"].strip()},)
        replan_when = ("The task or available actions need revision.",)
        completion = "Finite task achieved." if raw["stop_when_complete"] else "Continue until updated or cancelled."
    else:
        priorities = _text_list(raw.get("priorities"), "priorities")
        replan_when = _text_list(raw.get("replan_when"), "replan_when")
        completion = _text(raw.get("completion_criteria"), "completion_criteria", 600)
        raw_rules = raw.get("decision_rules")
        if not isinstance(raw_rules, list) or not 1 <= len(raw_rules) <= MAX_DECISION_RULES:
            raise ValueError(f"decision_rules must contain 1-{MAX_DECISION_RULES} alternatives")
        rules = []
        ids = {"replan", "complete"}
        for rule in raw_rules:
            if not isinstance(rule, dict):
                raise ValueError("each decision rule must be an object")
            rule_id = _text(rule.get("id"), "rule.id", 40)
            if rule_id in ids or not rule_id.isascii() or any(not (c.isalnum() or c == "_") for c in rule_id):
                raise ValueError("rule.id must be unique ASCII letters/digits/underscores, not replan/complete")
            ids.add(rule_id)
            rules.append({"id": rule_id, "when": _text(rule.get("when"), "rule.when", 600),
                          "intent": _text(rule.get("intent"), "rule.intent", 1000)})
    constraints = raw.get("continuous_constraints", [])
    if not isinstance(constraints, list) or len(constraints) > MAX_DECISION_RULES:
        raise ValueError(f"continuous_constraints must contain 0-{MAX_DECISION_RULES} entries")
    constraints = tuple(_text(item, "continuous_constraints", 600) for item in constraints)
    return JevGoal(raw["objective"].strip(), tuple(cleaned), raw["guidance"].strip(),
                   review, raw["stop_when_complete"], tuple(dict(x) for x in options),
                   tuple(priorities), tuple(rules), tuple(replan_when), completion,
                   continuous_constraints=constraints)


def _text(value: Any, name: str, limit: int) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
        raise ValueError(f"{name} must contain 1-{limit} characters")
    return value.strip()


def _text_list(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_DECISION_RULES:
        raise ValueError(f"{name} must contain 1-{MAX_DECISION_RULES} entries")
    return tuple(_text(item, name, 600) for item in value)


def jev_goal_tool_schema() -> dict[str, Any]:
    from .flight_skills import skill_tool_schema, skills_enabled
    if skills_enabled():
        return skill_tool_schema()
    return strategy_tool_schema(name="execute_jev_goal", target_fields=TARGET_FIELDS, extra_properties={
        "configuration_options": {"type": "array", "maxItems": 2, "items": {
            "type": "object", "properties": {
                key: {"type": "integer", "minimum": lo, "maximum": hi}
                for key, (lo, hi) in CONFIG_RANGES.items()}, "additionalProperties": False}},
    })


def control_candidates(base: tuple[int, ...], steps: tuple[int, ...], goal: JevGoal) -> dict[str, tuple[int, ...]]:
    validate_control_vector(base)
    configurations = [base[4:]]
    for option in goal.configuration_options:
        configurations.append(tuple(option.get(name, base[i]) for i, name in enumerate(CONTROL_CHANNELS) if i >= 4))
    vectors = dict.fromkeys(
        tuple(max(-100 if i < 3 else 0, min(100, base[i] + delta[i] * steps[i])) for i in range(4)) + config
        for config in configurations for delta in itertools.product((-1, 0, 1), repeat=4)
    )
    labels = {vector: f"c{i:03d}" for i, vector in enumerate(vectors)}
    # Keep fine joint adjustments, but also make absolute commands reachable in one decision.
    # At most 243 fine vectors + 9 anchors, below the 255-option Choice limit.
    for index, config in enumerate(dict.fromkeys(configurations)):
        labels[base[:3] + (0,) + config] = f"idle_throttle_config_{index}"
        labels[base[:3] + (100,) + config] = f"full_throttle_config_{index}"
        labels[(0, 0, 0, base[3]) + config] = f"center_primary_axes_config_{index}"
    return {label: vector for vector, label in labels.items()}


class JevClient(SemanticJevClient):
    """Legacy X-Plane vector selector; semantic intent selection lives in the shared client."""
    def decide(self, state: dict[str, Any], candidates: dict[str, tuple[int, ...]], goal: JevGoal) -> dict[str, Any]:
        criteria = {key: str(list(value)) for key, value in candidates.items()}
        return self._choose("control", state, JEV_INSTRUCTIONS, criteria)
