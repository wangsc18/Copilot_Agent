"""Session-scoped observation instructions and the communication-only model tool."""
from __future__ import annotations

import json
import math
import threading
import time


SPEAK_TOOL = "speak_to_user"
MAX_COMMUNICATION_TOPICS = 12
RECENT_DIALOGUE_MESSAGES = 6
URGENCY = {"routine": 0, "caution": 1, "warning": 2, "critical": 3}
TARGET_TOOL = "set_monitoring_targets"
SPEAK_SCHEMA = {"type": "function", "function": {
    "name": SPEAK_TOOL,
    "description": "Tell the partner one useful, evidence-grounded observation now. No control side effects.",
    "parameters": {"type": "object", "additionalProperties": False,
                   "properties": {"message": {"type": "string", "description": "One or two short sentences for display and speech."},
                                  "topic": {"type": "string", "description": "Identifier for ONE affected quantity or capability and its specific issue, not the entire task. Reuse only for the same issue. A different quantity, failure mechanism or lost capability needs a separate topic."},
                                  "change": {"type": "string", "enum": ["new", "repeat", "escalation", "improving", "resolved"],
                                             "description": "new: first notice; repeat: numerical update; escalation: substantially new urgency or required action; improving: recovery underway but the issue remains; resolved: the issue itself is no longer present."},
                                  "urgency": {"type": "string", "enum": list(URGENCY),
                                              "description": "routine: informational or resolved; caution: attention needed; warning: prompt corrective action; critical: immediate severe danger or loss of control. A routine tracking deviation is not critical."},
                                  "goal_checks": {"type": "array", "description": "Copy the id and computed relation for EVERY entry in goal_comparisons. Never derive a different relation from old dialogue.",
                                                  "items": {"type": "object", "additionalProperties": False,
                                                            "properties": {"id": {"type": "string"},
                                                                           "relation": {"type": "string", "enum": ["above", "below", "equal", "unknown"]}},
                                                            "required": ["id", "relation"]}},
                                  "evidence": {"type": "string", "description": "The observed facts and task context justifying interruption; log only."}},
                   "required": ["message", "evidence", "topic", "change", "urgency", "goal_checks"]}}}


def target_tool_schema(fields):
    return {"type": "function", "function": {"name": TARGET_TOOL,
        "description": "Extract explicit numeric monitoring goals, not aircraft commands or inferred operating limits.",
        "parameters": {"type": "object", "additionalProperties": False,
            "properties": {"targets": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"field": {"type": "string", "enum": list(fields)},
                               "value": {"type": "number"},
                               "operator": {"type": "string", "enum": ["equal", "minimum", "maximum"]},
                               "tolerance": {"type": ["number", "null"], "minimum": 0}},
                "required": ["field", "value", "operator", "tolerance"]}}}, "required": ["targets"]}}}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_targets(arguments, fields):
    if not isinstance(arguments, dict) or set(arguments) != {"targets"} or not isinstance(arguments["targets"], list):
        raise ValueError("invalid monitoring targets")
    targets, used = [], set()
    for item in arguments["targets"]:
        if (not isinstance(item, dict) or set(item) != {"field", "value", "operator", "tolerance"}
                or not isinstance(item["field"], str) or item["field"] not in fields
                or not _number(item["value"]) or not isinstance(item["operator"], str)
                or item["operator"] not in {"equal", "minimum", "maximum"}
                or (item["tolerance"] is not None and
                    (not _number(item["tolerance"]) or item["tolerance"] < 0))):
            raise ValueError("invalid monitoring target entry")
        key = (item["field"], item["operator"])
        if key in used:
            raise ValueError("duplicate monitoring target")
        used.add(key)
        targets.append(dict(item, id=f"goal-{len(targets)}"))
    return targets


class CommunicationMemory:
    """Shared reply history and per-issue speech deduplication, without domain thresholds."""

    def __init__(self):
        self._lock = threading.Lock()
        self._revision = 0
        self._last_reply = None
        self._topics = {}

    def _record_reply(self, message, source):
        self._revision += 1
        self._last_reply = {"message": message, "source": source, "timestamp_s": time.time()}

    def record_reply(self, message, *, source="dialogue"):
        with self._lock:
            self._record_reply(message, source)

    def snapshot(self, supervision_revision):
        with self._lock:
            return {"revision": self._revision, "last_reply": self._last_reply,
                    "topics": [dict({k: v for k, v in item.items() if k != "sent_at"},
                                    seconds_since_notice=round(time.monotonic() - item["sent_at"], 2))
                               for (revision, _), item in self._topics.items() if revision == supervision_revision]}

    def accept(self, topic, change, message, *, supervision_revision, cooldown_s, urgency="caution"):
        if change == "resolved" and urgency != "routine":
            return False
        now = time.monotonic()
        key = (supervision_revision, topic)
        with self._lock:
            previous = self._topics.get(key)
            if previous:
                if change == "resolved" and previous["change"] == "resolved":
                    return False
                transition = change in {"escalation", "resolved"} and change != previous["change"]
                raised_urgency = URGENCY[urgency] > URGENCY[previous["urgency"]]
                reopened = previous["change"] == "resolved" and change != "resolved"
                if now - previous["sent_at"] < cooldown_s and not (transition or raised_urgency or reopened):
                    return False
            elif change == "repeat" and self._last_reply:
                if time.time() - self._last_reply["timestamp_s"] < cooldown_s:
                    return False
            self._topics.pop(key, None)
            self._topics[key] = {"topic": topic, "change": change, "urgency": urgency,
                                 "message": message, "sent_at": now}
            if len(self._topics) > MAX_COMMUNICATION_TOPICS:
                self._topics.pop(next(iter(self._topics)))
            self._record_reply(message, "proactive")
            return True


class SupervisionBrief:
    def __init__(self):
        self._lock = threading.Lock()
        self._revision = 0
        self._instructions = ()
        self._effective_from = None
        self._targets = []

    def change(self, text=None, *, amend=False):
        with self._lock:
            self._revision += 1
            self._effective_from = time.time()
            self._instructions = ((self._instructions if amend else ()) + (text,)) if text else ()
            self._targets = []
            return self._snapshot()

    def bind_targets(self, revision, targets):
        with self._lock:
            if revision != self._revision:
                return False
            self._targets = targets
            return True

    def comparisons(self, latest):
        with self._lock:
            targets = list(self._targets)
        comparisons = []
        for target in targets:
            current = (latest or {}).get(target["field"])
            delta = current - target["value"] if _number(current) else None
            relation = "unknown" if delta is None else "above" if delta > 0 else "below" if delta < 0 else "equal"
            comparisons.append(dict(target, current=current if _number(current) else None,
                                    current_minus_target=round(delta, 6) if delta is not None else None,
                                    relation=relation))
        return comparisons

    def _snapshot(self):
        return {"revision": self._revision, "instructions": list(self._instructions),
                "effective_from_s": self._effective_from, "authority": "observe_and_speak_only",
                "targets": list(self._targets)}

    def snapshot(self):
        with self._lock:
            return self._snapshot()


def check_speech_grounding(client, payload, context):
    """Check prose as well as structured fields; no keyword-based language parsing."""
    return client.ask({"message": payload["reply"], "evidence": payload["evidence"],
                       "goal_comparisons": context.get("goal_comparisons"),
                       "supervision": context.get("supervision"),
                       "latest": context.get("latest"),
                       "topic": payload["topic"], "change": payload["change"], "urgency": payload["urgency"]}, {
        "consistency": {"type": "choice", "instructions": (
            "Check the candidate communication against computed goal_comparisons and measured state. "
            "Accept harmless rounding and qualitative advice. Reject a statement that reverses an "
            "above/below/equal relation, reinterprets an equal goal as a lower bound, treats returning "
            "toward the target as a failure merely for reversing direction, or declares an active "
            "unresolved issue resolved. Immediate recovery from a loss of control may override goal "
            "tracking. Do not invent thresholds or insist a correct reply mention every instrument. "
            "A recommendation is not proof of execution. Compare meaning, not keywords."),
            "criteria": {"accept": "The message and suggested direction are consistent with the supplied facts and goal.",
                         "revise": "The message contradicts a supplied numeric relation or materially misrepresents goal progress/recovery."}}})

def read_speech_choice(choice, *, goal_comparisons=(), minimum_urgency="routine"):
    """An ordinary assistant message isn't a tool invocation and must never be spoken."""
    calls = choice.message.tool_calls or []
    if not calls and choice.finish_reason == "stop":
        return {"notify": False}
    if (choice.finish_reason != "tool_calls" or len(calls) != 1
            or calls[0].function.name != SPEAK_TOOL):
        raise ValueError("incomplete or unexpected proactive speech tool call")
    args = json.loads(calls[0].function.arguments)
    if (not isinstance(args, dict) or set(args) != {"message", "evidence", "topic", "change", "urgency", "goal_checks"} or
            not all(isinstance(args[k], str) and args[k].strip() for k in ("message", "evidence", "topic", "change", "urgency")) or
            args["change"] not in {"new", "repeat", "escalation", "improving", "resolved"} or
            args["urgency"] not in URGENCY or not isinstance(args["goal_checks"], list)):
        raise ValueError("invalid proactive speech arguments")
    checks = args["goal_checks"]
    if any(not isinstance(check, dict) or set(check) != {"id", "relation"} or
           not all(isinstance(v, str) for v in check.values()) for check in checks):
        raise ValueError("invalid goal checks")
    expected = {item["id"]: item["relation"] for item in goal_comparisons}
    if len(checks) != len(expected) or {item["id"]: item["relation"] for item in checks} != expected:
        raise ValueError("goal relation mismatch; required goal_checks=" + json.dumps(expected))
    urgency = max((args["urgency"], minimum_urgency), key=URGENCY.__getitem__)
    if args["change"] == "resolved" and urgency != "routine":
        raise ValueError("a still-active hazard cannot be resolved; use improving or escalation")
    message = args["message"].strip()
    return {"notify": True, "reply": message, "overlay": message[:90], "evidence": args["evidence"],
            "topic": args["topic"].strip(), "change": args["change"], "urgency": urgency,
            "goal_checks": checks}
