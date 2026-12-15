"""Reasoning contract for abnormal task interruption; no sensor-rule fault classifier."""
from __future__ import annotations

from .flight_skills import SKILL_PLANNER_PROMPT, parse_policy, skill_tool_schema


EXCEPTION_TOOL = "assess_flight_exception"
EXCEPTION_PROMPT = """Assess the latest observed situation and the active collaboration task.
Return ONLY one assess_flight_exception tool call. This is an exception assessment, NOT an ordinary
target-preserving review. Decide semantically from measured observations, temporal change, previous
alerts, execution feedback and available skills. Normal throttle changes, expected maneuvers, unused
array slots and missing sensors are NOT proof of a fault. Do not wait for a crash to notice sustained
loss of a required capability. Distinguish an observed indication from a suspected root cause.

current_context is refreshed when this assessment starts. Its latest observations and active task
take precedence over historical_trigger, previous_spoken_alert and older trend windows. Those older
items explain WHY a review was requested, not what is true now. Quote current measurements in evidence.
Explicitly compare old and current readings before carrying an earlier diagnosis forward: running,
RPM, fuel flow and oil pressure showing recovery cannot be described as a currently stopped engine
merely because the previous alert said so. A lingering descent can reflect the preceding glide, not
continued loss of power. Assess present capability and recovery progress instead.
An already accepted user request to resume is authorization; do not ask for that approval again.

initial_response_result may describe an authored first response already submitted by Jev BEFORE this
assessment. current_context.control.intervention.initial_response identifies that response even if
the triggering event is older. Inspect actual skill feedback and latest state, not just acceptance.
The original user task is stored in intervention.suspended_task. An initial response is provisional,
not an established diagnosis or a validated full emergency procedure. Explain or correct a mistaken
selection using fresh evidence. Do not repeatedly submit the same policy merely to endorse it.
Use observe to KEEP an appropriate response without another announcement; advise for a new useful
explanation without changing controls; intervene to AMEND/REPLACE it with a complete skill bundle.
The executor retains the original suspended task across refinements. If a response froze configuration
or mission transitions, explicitly consider these when revising it. Recovery still follows the pilot's
authorization, not an automatic restart of the suspended departure sequence. Avoid repeating the short
initial notice; speak only new findings or meaningful execution changes. No additional tool round is
needed to acknowledge an already active initial response.

action=observe: normal progress or an unchanged, adequately handled situation; notify=false, no policy.
action=advise: inform the user of a new material issue or outcome; no executable change is justified
or supported. Give evidence plus one useful next action; policy=null.
action=intervene: the current task has become infeasible/inappropriate and supported skills can improve
the situation NOW. Supply a compact COMPLETE replacement policy (normally one persistent stage).
The runtime suspends the original task, invalidates older planning results and executes the new policy.
You MAY change altitude/speed/heading requirements for this explicit intervention. Use user_targets=[]:
these are temporary exception objectives, not new user instructions. Do not return keep here.
Do not repeatedly reinstall the same intervention if skill_feedback already shows its progress.

For airborne loss of usable power, prioritize speed/attitude over the old climb or altitude-hold goal.
On the supported C172, compose heading_hold (current magnetic heading for straight stabilization),
glide_airspeed (controller.glide_kts) and explicit throttle_hold. Do NOT pair glide with altitude_capture
or airspeed_hold via throttle. Native AP remains the inner loop; glide_airspeed adapts the VS setpoint.
A subsystem warning alone does not establish total engine failure. Consult domain_reference when
interpreting indications and their possible consequences; do not dismiss an unresolved warning
merely because the main task is progressing. An unexpected recovery warrants reassessment, NOT
automatic resumption of the suspended mission. User approval/new instructions decide resumption.
Engine restart, fuel/electrical switching, landing-site selection, flare and autoland are not available
skills. Explain such limitations instead of inventing actions. No reset/repair of injected faults.

reply is a concise observation and recommendation in at most TWO short sentences. Do not claim an
action was executed, a fault was repaired or flight stabilized before readback; runtime appends the
submission outcome. observation of stable flight is not proof the underlying fault is repaired.
reason is one short explanation of the decision; evidence is up to four specific observed facts.
Use aircraft-provided reference values; do not invent checklist speeds or target values.
"""


def exception_prompt():
    # Reuse exact skill semantics, but the exception contract overrides ordinary review restrictions.
    return SKILL_PLANNER_PROMPT + "\nThe following EXCEPTION contract overrides ordinary planner instructions:\n" + EXCEPTION_PROMPT


def exception_tool_schema():
    policy = skill_tool_schema()["function"]["parameters"]
    policy["properties"]["update"]["enum"] = ["replace"]
    properties = {
        "action": {"type": "string", "enum": ["observe", "advise", "intervene"]},
        "notify": {"type": "boolean"}, "reply": {"type": "string"}, "overlay": {"type": "string"},
        "reason": {"type": "string"},
        "evidence": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        "policy": {"anyOf": [policy, {"type": "null"}]},
    }
    return {"type": "function", "function": {"name": EXCEPTION_TOOL,
        "description": "Assess observed anomalies; advise or suspend the current task with executable atomic skills.",
        "parameters": {"type": "object", "properties": properties, "required": list(properties),
                       "additionalProperties": False}}}


def parse_exception_response(raw):
    if not isinstance(raw, dict) or raw.get("action") not in {"observe", "advise", "intervene"}:
        raise ValueError("invalid exception action")
    if type(raw.get("notify")) is not bool:
        raise ValueError("exception notify must be boolean")
    for field in ("reply", "overlay", "reason"):
        if not isinstance(raw.get(field), str):
            raise ValueError(f"exception {field} must be text")
    evidence = raw.get("evidence")
    if not isinstance(evidence, list) or len(evidence) > 4 or any(not isinstance(e, str) or not e.strip() for e in evidence):
        raise ValueError("invalid exception evidence")
    if raw["action"] != "observe" and (not raw["notify"] or not raw["reply"].strip()):
        raise ValueError("advice/intervention must notify the user")
    if raw["action"] == "observe" and raw["notify"]:
        raise ValueError("observe must not interrupt the user")
    result = dict(raw)
    if raw["action"] == "intervene":
        if not evidence or not raw["reason"].strip():
            raise ValueError("intervention requires a reason and evidence")
        policy = parse_policy(raw.get("policy"))
        if policy["update"] != "replace" or policy.get("user_targets") != [] or policy.get("request_id"):
            raise ValueError("intervention requires replace, empty user_targets and no reused user request")
        result["policy"] = policy
    elif raw.get("policy") is not None:
        raise ValueError("non-intervention must not contain an executable policy")
    return result
