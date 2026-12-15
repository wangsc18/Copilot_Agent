"""Bind authored initial-response policies; semantic selection belongs to Jev."""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

from .flight_skills import overlay, parse_policy


def execution_reference(context):
    control = context.get("control") or {}
    return {
        "expected_task_generation": (control.get("task") or {}).get("generation"),
        "predecessor_plan_id": (control.get("active_plan") or {}).get("plan_id"),
        "expected_stage_revision": control.get("stage_revision"),
    }


def _lookup(context, path):
    value = context
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"response binding unavailable: {path}")
    return value


class InitialResponseLibrary:
    def __init__(self, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("schema_version") != 1 or not raw.get("profile_ids"):
            raise ValueError("initial responses require schema_version=1 and profile_ids")
        self.profile_ids = raw["profile_ids"]
        self.policies = {}
        for item in raw.get("responses", []):
            key = item.get("id", "")
            if not re.fullmatch(r"response_[a-z0-9_]+", key) or key in self.policies:
                raise ValueError("response IDs must be unique response_ identifiers")
            if item.get("kind") not in {"control", "notify"} or type(item.get("version")) is not int:
                raise ValueError("response requires kind and integer version")
            for field in ("when", "effect", "do_not_use", "exit", "validation_status"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(f"response {key} requires {field}")
            if not all(isinstance(item.get("notice", {}).get(lang), str) for lang in ("en", "zh")):
                raise ValueError("response requires en/zh notices")
            self.policies[key] = item
        if not self.policies:
            raise ValueError("initial response library is empty")

    def bind(self, key, context):
        item = self.policies[key]
        if (context.get("aircraft_profile") or {}).get("profile_id") not in self.profile_ids:
            raise ValueError("response aircraft profile mismatch")
        if item["kind"] == "notify":
            return None
        latest, control = context.get("latest") or {}, context.get("control") or {}
        if latest.get("on_ground_any") != 0:
            raise ValueError("this initial response requires a measured airborne state")
        active = control.get("active_plan") or {}
        if active.get("schema_version") != 3 or control.get("runtime_mode") != "active":
            raise ValueError("initial control requires an active skill task")
        if (control.get("task") or {}).get("generation") is None:
            raise ValueError("initial control requires a current task")
        skills = []
        if item.get("inherit_current_skills"):
            stage = next((s for s in active["stages"] if s["id"] == control.get("skill_stage")), None)
            if stage is None:
                raise ValueError("current skill stage unavailable")
            skills = copy.deepcopy(stage["skills"])
            if any(s["skill"] == "ground_track" for s in skills):
                raise ValueError("this response cannot inherit a departure stage")
        updates = copy.deepcopy(item["skills"])
        for skill in updates:
            for name, value in skill["params"].items():
                if isinstance(value, dict):
                    if set(value) != {"from"}:
                        raise ValueError("response parameter must be a literal or a from binding")
                    skill["params"][name] = _lookup(context, value["from"])
        skills = overlay(skills, updates)
        supported = {s["id"] for s in (control.get("controller") or {}).get("atomic_skills", [])
                     if s.get("supported")}
        if any(s["skill"] not in supported for s in skills):
            raise ValueError("response requires unavailable skills")
        return parse_policy({
            "schema_version": 3, "objective": item["effect"], "update": "replace",
            "initial_stage": "initial_response", "user_targets": [],
            "review_after_s": item.get("review_after_s", 60),
            "stages": [{"id": "initial_response", "intent": item["effect"],
                        "skills": skills, "transitions": []}],
        })

    def options(self, context):
        result = {}
        for key, item in self.policies.items():
            try:
                self.bind(key, context)
            except (KeyError, TypeError, ValueError):
                continue
            result[key] = {name: item[name] for name in
                           ("kind", "when", "effect", "do_not_use", "exit", "validation_status")}
        return result

    def metadata(self, key):
        item = self.policies[key]
        return {name: copy.deepcopy(item[name]) for name in
                ("id", "version", "validation_status", "effect", "exit", "notice", "kind")}
