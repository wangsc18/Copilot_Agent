"""Versioned atomic AP skills and bounded, declarative policy compositions."""
from __future__ import annotations

import copy
import math
import os
import re


# Bounds validate units/serialization, not a substitute for aircraft limitations.
CATALOG = {
    "ground_track": ("lateral", {"heading_deg": (0, 360)}, "c172_assist"),
    "heading_hold": ("lateral", {"heading_deg": (0, 360)}, "dual_axis"),
    "bank_hold": ("lateral", {"bank_deg": (-30, 30)}, "attitude_hold"),
    "nav_track": ("lateral", {}, "dual_axis"),
    "pitch_transition": ("vertical", {"pitch_deg": (-10, 15)}, "pitch"),
    "vertical_speed": ("vertical", {"rate_fpm": (-6000, 6000)}, "dual_axis"),
    "glide_airspeed": ("vertical", {"airspeed_kts": (55, 90)}, "c172_assist"),
    "altitude_capture": ("vertical", {"altitude_ft": (-2000, 60000), "max_vs_fpm": (1, 6000)}, "altitude"),
    "airspeed_hold": ("power", {"airspeed_kts": (30, 400)}, "speed"),
    "throttle_hold": ("power", {"ratio": (0, 1)}, None),
    "set_flaps": ("flaps", {"ratio": (0, 1)}, None),
    "parking_brake": ("brake", {"enabled": (0, 1)}, None),
}
UNSUPPORTED = ["taxi_route", "geometric_leg_tracking", "flare", "autoland"]
CONDITION_FIELDS = {
    "airspeed_kts", "altitude_ft", "radio_altitude_ft", "vertical_speed_fpm",
    "on_ground_any", "pitch_deg", "roll_deg", "heading_magnetic_deg",
}
OPS = {"ge": lambda a, b: a >= b, "le": lambda a, b: a <= b, "eq": lambda a, b: a == b}
MAX_STAGES = 12
COMPLETION_STANDARDS = {
    "altitude_capture": {"altitude_tolerance_ft": 20, "vertical_speed_tolerance_fpm": 100,
                         "requires_target_altitude_hold": True},
    "set_flaps": {"ratio_tolerance": 0.02, "requires_actual_readback": True},
    "glide_airspeed": {"airspeed_tolerance_kts": 5, "bank_limit_deg": 10,
                       "speed_rate_limit_kts_s": 2, "stable_for_s": 3},
}


def skills_enabled():
    value = os.getenv("JEV_AP_EXECUTION", "legacy").strip().lower()
    if value not in {"skills", "legacy"}:
        raise ValueError("JEV_AP_EXECUTION must be skills or legacy")
    return os.getenv("JEV_LOW_LEVEL", "direct").strip().lower() == "autopilot" and value == "skills"


def slot(skill):
    if skill["skill"] == "airspeed_hold" and skill["params"].get("via") == "pitch":
        return "vertical"
    return CATALOG[skill["skill"]][0]


def number(value, name, bounds=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric")
    if bounds and not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{name} outside {bounds}")
    return value


def parse_policy(raw):
    if not isinstance(raw, dict) or type(raw.get("schema_version")) is not int or raw["schema_version"] != 3:
        raise ValueError("skill policy requires schema_version=3")
    policy = copy.deepcopy(raw)
    if not isinstance(policy.get("objective"), str) or not 1 <= len(policy["objective"].strip()) <= 1000:
        raise ValueError("objective requires 1-1000 characters")
    if policy.get("update") not in {"replace", "amend"}:
        raise ValueError("update must be replace or amend")
    stages = policy.get("stages")
    if not isinstance(stages, list) or not 1 <= len(stages) <= MAX_STAGES:
        raise ValueError(f"stages requires 1-{MAX_STAGES} entries")
    ids = set()
    for stage in stages:
        if not isinstance(stage, dict):
            raise ValueError("stage must be an object")
        name = stage.get("id", "")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", name)
                or name in ids or name in {"continue", "review"}):
            raise ValueError("stage id must be unique ASCII identifier")
        ids.add(name)
        if not isinstance(stage.get("intent"), str) or not 1 <= len(stage["intent"]) <= 1000:
            raise ValueError("stage intent required")
        skills = stage.get("skills")
        if not isinstance(skills, list) or not 1 <= len(skills) <= len(CATALOG):
            raise ValueError("stage requires a bounded nonempty skills list")
        slots = set()
        for item in skills:
            if not isinstance(item, dict) or item.get("skill") not in CATALOG:
                raise ValueError(f"unsupported skill: {item}")
            name = item["skill"]
            params = item.get("params")
            if not isinstance(params, dict):
                raise ValueError("skill params must be an object")
            expected = set(CATALOG[name][1])
            extra = {"via"} if name == "airspeed_hold" else {"source"} if name == "nav_track" else set()
            if set(params) != expected | extra:
                raise ValueError(f"{name} params must be {sorted(expected | extra)}")
            for key, bounds in CATALOG[name][1].items():
                number(params[key], key, bounds)
            if name == "parking_brake" and params["enabled"] not in (0, 1):
                raise ValueError("parking_brake.enabled must be 0 or 1")
            if name == "airspeed_hold" and params["via"] not in {"pitch", "throttle"}:
                raise ValueError("airspeed_hold.via must be pitch or throttle")
            if name == "nav_track" and params["source"] not in {"nav1", "nav2", "gps1"}:
                raise ValueError("nav source must be nav1, nav2 or gps1")
            resource = slot(item)
            if resource in slots:
                raise ValueError(f"conflicting skills own {resource}")
            slots.add(resource)
        transitions = stage.setdefault("transitions", [])
        if not isinstance(transitions, list) or len(transitions) > MAX_STAGES:
            raise ValueError("invalid transitions")
        for transition in transitions:
            conditions = transition.get("all") if isinstance(transition, dict) else None
            if not isinstance(conditions, list) or not 1 <= len(conditions) <= 6:
                raise ValueError("each transition requires 1-6 conditions")
            transition["stable_for_s"] = number(transition.get("stable_for_s", 0), "stable_for_s", (0, 86400))
            for condition in conditions:
                if isinstance(condition, dict) and "skill" in condition:
                    if (set(condition) != {"skill", "status"}
                            or condition["skill"] not in COMPLETION_STANDARDS
                            or condition["status"] != "target_reached"
                            or condition["skill"] not in {s["skill"] for s in skills}):
                        raise ValueError("feedback condition requires a supported skill in this stage and target_reached")
                    continue
                if (not isinstance(condition, dict) or condition.get("field") not in CONDITION_FIELDS
                        or condition.get("op") not in OPS):
                    raise ValueError("invalid transition condition")
                number(condition.get("value"), "condition.value")
    if policy.get("initial_stage") not in ids:
        raise ValueError("initial_stage must identify a stage")
    for stage in stages:
        if any(t.get("to") not in ids or t["to"] == stage["id"] for t in stage["transitions"]):
            raise ValueError("transition must point to a different existing stage")
    if policy["update"] == "amend" and (len(stages) != 1 or stages[0]["transitions"]):
        raise ValueError("amend uses one sparse stage without transitions; replace replans the composition")
    policy["review_after_s"] = number(policy.get("review_after_s", 60), "review_after_s", (2, 120))
    validate_user_targets(policy)
    return policy


def validate_user_targets(policy):
    """Explicit user requirements carry absolute values tied to executable parameters."""
    targets = policy.get("user_targets", [])
    if not isinstance(targets, list) or len(targets) > MAX_STAGES * len(CATALOG):
        raise ValueError("invalid user_targets")
    seen = set()
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError("user target must be an object")
        key = (target.get("stage_id"), target.get("skill"), target.get("param"))
        if not all(isinstance(k, str) for k in key) or key in seen:
            raise ValueError("invalid or duplicate user target")
        seen.add(key)
        value = number(target.get("value"), "user_target.value")
        if not isinstance(target.get("source_text"), str) or not target["source_text"].strip():
            raise ValueError("user target requires source_text")
        if target.get("basis") not in {"absolute", "actual_heading", "previous_target", "suspended_target"}:
            raise ValueError("invalid user target basis")
        if "reference_stage_id" in target and (target["basis"] != "suspended_target"
                or not isinstance(target["reference_stage_id"], str) or not target["reference_stage_id"]):
            raise ValueError("reference_stage_id requires suspended_target and a nonempty stage id")
        is_heading = key[1] in {"heading_hold", "ground_track"} and key[2] == "heading_deg"
        if target["basis"] == "actual_heading" or "delta_deg" in target:
            if not is_heading or target["basis"] == "absolute":
                raise ValueError("delta_deg requires a relative heading target")
            number(target.get("delta_deg"), "user_target.delta_deg", (-360, 360))
        skill = next((s for stage in policy["stages"] if stage["id"] == key[0]
                      for s in stage["skills"] if s["skill"] == key[1]), None)
        if skill is None or skill["params"].get(key[2]) != value:
            raise ValueError("user target disagrees with skill parameter")


def bind_request_targets(policy, request):
    """Resolve relative references from the immutable observation taken at request receipt."""
    policy = parse_policy(policy)
    if "user_targets" not in policy:
        raise ValueError("new user plans require user_targets (empty when no explicit numeric target)")
    for target in policy["user_targets"]:
        if target["basis"] == "absolute":
            continue
        is_heading = target["skill"] in {"heading_hold", "ground_track"} and target["param"] == "heading_deg"
        if target["basis"] == "actual_heading":
            base = request.get("heading_magnetic_deg")
        elif target["basis"] == "suspended_target":
            suspended = request.get("suspended_reference") or {}
            stage_id = target.get("reference_stage_id", suspended.get("stage_id"))
            base = suspended.get("targets_by_stage", {}).get(stage_id, {}).get(target["skill"], {}).get(target["param"])
            if base is None:
                raise ValueError(f"suspended target unavailable: {stage_id}/{target['skill']}.{target['param']}")
            target["reference_stage_id"] = stage_id
        elif is_heading:
            base = request.get("previous_heading_deg")
        else:
            base = request.get("previous_targets", {}).get(target["skill"], {}).get(target["param"])
        if base is None and target["basis"] == "previous_target":
            raise ValueError(f"current-stage target unavailable: {target['skill']}.{target['param']}; "
                             "previous_target refers only to the active stage. For a suspended mission use "
                             "suspended_target with request_reference.suspended_reference and reference_stage_id")
        number(base, f"frozen reference for {target['skill']}.{target['param']}")
        expected = (base + target.get("delta_deg", 0)) % 360 if is_heading else base
        # The model identifies the reference and intent; arithmetic belongs to the runtime.
        for stage in policy["stages"]:
            if stage["id"] == target["stage_id"]:
                item = next(s for s in stage["skills"] if s["skill"] == target["skill"])
                item["params"][target["param"]] = expected
        target["value"] = expected
        target["reference_value"] = base
    policy["request_id"] = request["request_id"]
    return parse_policy(policy)


def validate_keep(raw):
    required = {"schema_version", "update", "review_after_s"}
    if (not isinstance(raw, dict) or type(raw.get("schema_version")) is not int
            or raw["schema_version"] != 3 or raw.get("update") != "keep"
            or not required <= raw.keys() or not raw.keys() <= required | {"objective", "user_targets"}):
        raise ValueError("keep requires schema_version, update, review_after_s and no executable changes")
    number(raw["review_after_s"], "review_after_s", (2, 120))
    # Some providers repeat descriptive metadata. It never changes a retained task.
    return {key: raw[key] for key in required}


def validate_defer(raw):
    if (not isinstance(raw, dict) or set(raw) != {"schema_version", "update", "reason"}
            or type(raw.get("schema_version")) is not int or raw["schema_version"] != 3
            or raw.get("update") != "defer" or not isinstance(raw.get("reason"), str)
            or not 1 <= len(raw["reason"].strip()) <= 400):
        raise ValueError("defer requires schema_version=3, update=defer and a concise reason; no executable changes")
    return {**raw, "reason": raw["reason"].strip()}


def stage_description(stage):
    return "; ".join(s["skill"] + " " + ", ".join(f"{k}={v}" for k, v in s["params"].items())
                     for s in stage["skills"])


def overlay(skills, updates):
    merged = {slot(s): copy.deepcopy(s) for s in skills}
    merged.update({slot(s): copy.deepcopy(s) for s in updates})
    return list(merged.values())


def merge_amendment(active, amendment, stage_id):
    """A sparse edit updates its resource in current AND future stages, not the task graph."""
    merged = copy.deepcopy(active)
    changes = amendment["stages"][0]["skills"]
    applied = set()
    # Follow the task graph; completed predecessors are not amended.
    reachable = {stage_id}
    pending = [stage_id]
    while pending:
        current_id = pending.pop()
        current = next(s for s in merged["stages"] if s["id"] == current_id)
        for transition in current["transitions"]:
            if transition["to"] not in reachable:
                reachable.add(transition["to"])
                pending.append(transition["to"])
    targets = merged.get("user_targets", [])
    for stage in merged["stages"]:
        if stage["id"] not in reachable:
            continue
        ground = any(s["skill"] == "ground_track" for s in stage["skills"])
        updates = []
        for change in changes:
            name = change["skill"]
            if ground and name in {"altitude_capture", "vertical_speed", "airspeed_hold", "nav_track", "bank_hold"}:
                continue
            update = copy.deepcopy(change)
            if ground and name == "heading_hold":
                update["skill"] = "ground_track"
            updates.append(update)
            applied.add(name)
        old_skills = {s["skill"]: s for s in stage["skills"]}
        stage["skills"] = overlay(stage["skills"], updates)
        changed_slots = {slot(s) for s in updates}
        targets = [t for t in targets if not (t["stage_id"] == stage["id"]
                   and slot(old_skills[t["skill"]]) in changed_slots)]
        for target in amendment.get("user_targets", []):
            for update in updates:
                original = next(s for s in changes if s["skill"] == target["skill"])
                if slot(original) == slot(update):
                    targets.append({**target, "stage_id": stage["id"], "skill": update["skill"]})
        stage["intent"] = stage_description(stage)
    if applied != {s["skill"] for s in changes}:
        raise ValueError("amendment has no compatible stage; replace the task composition")
    merged.update(initial_stage=stage_id, update="replace", user_targets=targets,
                  objective=amendment["objective"])
    if "request_id" in amendment:
        merged["request_id"] = amendment["request_id"]
    return parse_policy(merged)


def condition_matches(condition, snapshot, feedback=None):
    if "skill" in condition:
        return (feedback or {}).get(condition["skill"], {}).get("status") == condition["status"]
    value = getattr(snapshot, condition["field"], None)
    return (isinstance(value, (int, float)) and math.isfinite(value)
            and OPS[condition["op"]](value, condition["value"]))


def transitions_ready(stage, snapshot, feedback=None, stable_times=None):
    return [t["to"] for i, t in enumerate(stage["transitions"])
            if all(condition_matches(c, snapshot, feedback) for c in t["all"])
            and (stable_times or {}).get(i, 0) >= t.get("stable_for_s", 0)]


def catalog(capabilities=None, c172=False):
    caps = capabilities or {}
    result = []
    for name, (resource, params, need) in CATALOG.items():
        supported = (need is None or bool(caps.get(need)) or need == "c172_assist" and c172
                     or need == "altitude" and (c172 or caps.get("altitude_capture"))
                     or need == "pitch" and (c172 or caps.get("attitude_hold"))
                     or need == "speed" and (c172 or caps.get("autothrottle") or caps.get("speed_by_pitch")))
        result.append({"id": name, "slot": resource, "parameters": params, "supported": bool(supported),
                       **({"completion": COMPLETION_STANDARDS[name]} if name in COMPLETION_STANDARDS else {})})
    return result


SKILL_PLANNER_PROMPT = """Use execute_jev_goal with schema_version=3. Output only the tool call.
Compose atomic skills, not raw controls or invented named maneuvers. X-Plane native AP runs the
airborne loops. Existing C172 assistance handles aligned-runway departure, power and altitude capture.
Each stage is a FULL persistent bundle; lateral, vertical and power run together. One owner per slot.
List explicit transitions with all conditions: field/op/value (ge,le,eq). They run LOCALLY at 10 Hz,
without waiting for Jev. Jev chooses between eligible transitions and requests reasoning on anomalies.
Transitions also accept {skill:altitude_capture|set_flaps,status:target_reached} and optional
stable_for_s (default 0). For 'hold altitude 10 seconds then descend', require altitude_capture
target_reached with stable_for_s=10; for 'extend flaps for 10 seconds then retract', require
set_flaps target_reached with stable_for_s=10. Never substitute a raw altitude crossing or a write
acknowledgement for completion. Completion standards are in controller.atomic_skills[].completion.
All conditions must remain true for continuous simulation flight seconds; pause adds no time.
Each stage must execute before a later observation can advance it; installation never skips stages.
update=replace replaces the entire task; update=amend supplies ONE sparse stage with no transitions
and preserves the active composition and unaffected resources, including future stages. Use amend
for a new altitude, heading, speed, throttle or flaps within the same task. Do not reissue old config.
During departure, altitude/IAS amendments update the upcoming airborne stage, not runway controls.
For EVERY request, choose the initial stage from current measured state, not the user's task name:
if already airborne above handoff, 'take off to altitude' means the remaining airborne objective,
NOT ground_track or a restart of roll/rotation. For internal reviews, preserve the active skill_stage
and completed progress. A replacement must start at the
currently appropriate stage; ordinary progress does not require rebuilding the whole composition.
On internal_review, prefer {schema_version:3,update:keep,review_after_s:60} when no execution
change is needed. keep never reinstalls a plan. A review must retain current stage, user_targets,
absolute target values, and completion/hold requirements. Applied historical instructions are
context, never new commands: do not add a relative turn again. Only a new user request changes goals.
An independent exception-assessment channel can suspend an infeasible task; routine reviews cannot.
control.intervention (or state_context.jev_progress.intervention) records the suspended original task.
Resume it only on a new user instruction and after considering current observations, not automatically.
Restoring a suspended task restores its remaining objectives, not its original initial stage or
request_id. Current intervention targets and suspended mission targets are DIFFERENT references.
If current observations contradict the user's report of recovery and the required capability remains
unavailable, return {schema_version:3,update:defer,reason:"..."} for a USER request. The reason must be
at most two short sentences, in the user's language, naming the observed blocker and needed next action.
defer leaves the task unchanged and schedules nothing; do not claim the task has resumed or will resume
automatically. Do not invent a waiting transition using an unrelated proxy (e.g. VSI>=0 does NOT prove
engine recovery, and idle-power glide cannot create the climb it waits for). Fault flags being cleared
do not establish restored physical capability; inspect current system indications. Do not invent an
engine-restart skill. If the requested capability IS available, produce the appropriate airborne plan.
defer is not available in internal reviews or exception assessments.
For user requests, return user_targets entries for every explicitly requested numeric target:
{stage_id,skill,param,value,source_text,basis:absolute|actual_heading|previous_target|suspended_target,
delta_deg?,reference_stage_id?}.
value MUST equal the corresponding proposed skill parameter. For a relative turn use actual_heading
with signed delta_deg (right positive, left negative); the runtime computes the exact absolute value
from request_reference.heading_magnetic_deg at receipt, modulo 360. Do not depend on model arithmetic.
previous_target without delta_deg RETAINS a numeric parameter from request_reference.previous_targets,
which contains ONLY the CURRENT active stage, not the suspended mission. suspended_target reads
request_reference.suspended_reference.targets_by_stage[reference_stage_id]; use the saved stage_id
if omitted. Explicitly reference the relevant saved stage for future-stage objectives. This permits
resuming a saved speed/altitude without confusing it with the temporary glide or other intervention.
For heading only, previous_target may
also carry delta_deg when the user explicitly modifies the PREVIOUS TARGET rather than actual heading.
Never guess a missing reference. Cancelling a future action requires replace with the remaining graph
and without that transition; a parameter-only amend does not remove scheduled actions.
Use [] if there are no explicit numeric targets. objective describes the full UPDATED task, not
just the edit; each intent must agree with its parameters. Amendments use the sparse stage_id.
Units: altitude MSL feet; radio altitude AGL feet; speeds knots; VS ft/min; angles degrees;
throttle/flaps ratio 0..1 (not degrees or percent); brake enabled 0/1.
Skills and exact params:
ground_track {heading_deg}; heading_hold {heading_deg}; bank_hold {bank_deg};
nav_track {source:nav1|nav2|gps1}; pitch_transition {pitch_deg};
vertical_speed {rate_fpm}; altitude_capture {altitude_ft,max_vs_fpm};
glide_airspeed {airspeed_kts};
airspeed_hold {airspeed_kts,via:throttle|pitch}; throttle_hold {ratio};
set_flaps {ratio}; parking_brake {enabled}.
ground_track/pitch_transition use existing C172 assistance only below its handoff AGL; airborne
pitch/bank require native attitude hold. NAV needs the already configured and valid selected source.
vertical_speed is sustained VS without inherited altitude capture. altitude_capture reaches and
HOLDS its target continuously. Fixed throttle replaces airspeed-by-throttle, never both together.
IAS-by-pitch occupies the vertical slot and requires native speed-by-pitch. Do not promise it on S-TEC.
glide_airspeed occupies the vertical slot, using C172 IAS feedback to command native AP VS, WITHOUT
altitude capture or throttle-based speed hold. Pair with heading_hold and explicit throttle_hold;
use controller.glide_kts for the configured glide reference. It is not an automatic landing skill.
Takeoff is roll [ground_track,throttle_hold=1,parking_brake=0], transition IAS>=rotate_kts to
rotation [ground_track,pitch_transition,throttle_hold=1], transition on_ground_any=0 AND
radio_altitude_ft>=handoff_agl_ft to climb [heading_hold,altitude_capture,airspeed_hold via throttle].
Use controller/profile values for rotation pitch, speed and handoff; retain the user's final altitude.
Do not put departure pitch and altitude capture in the same stage. Include heading control for
straight flight. No taxi route, unconfigured NAV, geometric circuit leg tracking, flare or autoland.
Terminal stages persist until user update/cancel. Policy validation is not proof of flight success.
Keep stages and intent concise; do not include reasoning or conversational text in the tool call.
"""


def skill_tool_schema(*, allow_keep=False, allow_defer=False):
    variants = []
    for name, (_, params, _) in CATALOG.items():
        props = {key: {"type": "number", "minimum": lo, "maximum": hi} for key, (lo, hi) in params.items()}
        if name == "airspeed_hold":
            props["via"] = {"type": "string", "enum": ["pitch", "throttle"]}
        if name == "nav_track":
            props["source"] = {"type": "string", "enum": ["nav1", "nav2", "gps1"]}
        variants.append({"type": "object", "properties": {
            "skill": {"type": "string", "enum": [name]}, "params": {
                "type": "object", "properties": props, "required": list(props), "additionalProperties": False}},
            "required": ["skill", "params"], "additionalProperties": False})
    condition = {"type": "object", "properties": {
        "field": {"type": "string", "enum": sorted(CONDITION_FIELDS)},
        "op": {"type": "string", "enum": list(OPS)}, "value": {"type": "number"}},
        "required": ["field", "op", "value"], "additionalProperties": False}
    feedback_condition = {"type": "object", "properties": {
        "skill": {"type": "string", "enum": list(COMPLETION_STANDARDS)},
        "status": {"type": "string", "enum": ["target_reached"]}},
        "required": ["skill", "status"], "additionalProperties": False}
    condition = {"anyOf": [condition, feedback_condition]}
    transition = {"type": "object", "properties": {"to": {"type": "string"},
        "stable_for_s": {"type": "number", "minimum": 0, "maximum": 86400},
        "all": {"type": "array", "minItems": 1, "maxItems": 6, "items": condition}},
        "required": ["to", "all"], "additionalProperties": False}
    stage = {"type": "object", "properties": {"id": {"type": "string"}, "intent": {"type": "string"},
        "skills": {"type": "array", "minItems": 1, "items": {"anyOf": variants}},
        "transitions": {"type": "array", "items": transition}},
        "required": ["id", "intent", "skills", "transitions"], "additionalProperties": False}
    props = {"schema_version": {"type": "integer", "enum": [3]}, "objective": {"type": "string"},
             "update": {"type": "string", "enum": ["replace", "amend"]}, "initial_stage": {"type": "string"},
             "stages": {"type": "array", "minItems": 1, "maxItems": MAX_STAGES, "items": stage},
             "review_after_s": {"type": "number", "minimum": 2, "maximum": 120}}
    props["user_targets"] = {"type": "array", "items": {"type": "object", "properties": {
        "stage_id": {"type": "string"}, "skill": {"type": "string", "enum": list(CATALOG)},
        "param": {"type": "string"}, "value": {"type": "number"}, "source_text": {"type": "string"},
        "basis": {"type": "string", "enum": ["absolute", "actual_heading", "previous_target", "suspended_target"],
                  "description": "absolute: explicit value; actual_heading: relative turn; previous_target: active-stage target; suspended_target: saved mission target. Runtime resolves references."},
        "reference_stage_id": {"type": "string", "description": "For suspended_target only: source stage in suspended_reference; defaults to its saved stage_id."},
        "delta_deg": {"type": "number", "minimum": -360, "maximum": 360,
                      "description": "Heading change only: right positive, left negative; omit when retaining a target."}},
        "required": ["stage_id", "skill", "param", "value", "source_text", "basis"],
        "additionalProperties": False}}
    parameters = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    if allow_keep:
        props["update"] = {"type": "string", "enum": ["replace", "amend", "keep"]}
        parameters["required"] = ["schema_version", "update", "review_after_s"]
    if allow_defer:
        props["update"]["enum"].append("defer")
        props["reason"] = {"type": "string", "maxLength": 400,
                           "description": "For defer only: observed blocker and next action in the user's language; no executable policy."}
        parameters["required"] = ["schema_version", "update"]
    return {"type": "function", "function": {"name": "execute_jev_goal",
        "description": "Compose or amend persistent atomic flight skills using X-Plane's autopilot.",
        "parameters": parameters}}
