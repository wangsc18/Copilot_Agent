from __future__ import annotations

"""Editable SOP policy loading and in-memory checks.

The policy is intentionally JSON-only so it can be edited without adding a new
runtime dependency. It is loaded once at startup and checked from memory on
control paths.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SopActionRule:
    blocked_phases: frozenset[str] = frozenset()
    blocked_risks: frozenset[str] = frozenset()
    min_value: float | None = None
    max_value: float | None = None
    max_abs_value: float | None = None
    max_heading_delta_deg: float | None = None
    message: str = "SOP blocks this action under current conditions."


@dataclass(frozen=True)
class SopPolicy:
    version: int = 1
    prompt_rules: tuple[str, ...] = field(default_factory=tuple)
    action_rules: dict[str, SopActionRule] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def default(cls, *, warnings: tuple[str, ...] = ()) -> "SopPolicy":
        return cls(
            version=1,
            prompt_rules=(
                "Treat the human pilot as pilot flying unless explicitly stated otherwise.",
                "Before advising or executing aircraft control changes, consider current phase, risks, and latest flight state.",
                "If a requested action conflicts with SOP, refuse execution briefly and state the SOP reason.",
            ),
            action_rules={
                "set_gear": SopActionRule(
                    blocked_phases=frozenset({"takeoff_roll"}),
                    message="SOP blocks landing gear change in the current phase.",
                ),
                "set_flaps": SopActionRule(
                    blocked_risks=frozenset({"overspeed_risk"}),
                    message="SOP blocks flap change while overspeed risk is active.",
                ),
                "set_target_pitch_deg": SopActionRule(
                    max_abs_value=10.0,
                    blocked_risks=frozenset({"stall_risk", "overspeed_risk"}),
                    message="SOP blocks aggressive pitch target under current conditions.",
                ),
                "turn_to_heading": SopActionRule(
                    max_heading_delta_deg=45.0,
                    blocked_risks=frozenset({"stall_risk", "unstable_approach"}),
                    message="SOP blocks large heading change under current conditions.",
                ),
            },
            warnings=warnings,
        )

    def prompt_summary(self) -> str:
        if not self.prompt_rules:
            return ""
        lines = ["SOP constraints:"]
        lines.extend(f"- {rule}" for rule in self.prompt_rules if rule.strip())
        return "\n".join(lines)

    def check_action(
        self,
        action_name: str,
        *,
        value: float | int | None = None,
        phase: str | None = None,
        risks: list[str] | tuple[str, ...] | set[str] | None = None,
        heading_delta_deg: float | None = None,
    ) -> list[str]:
        rule = self.action_rules.get(action_name)
        if rule is None:
            return []

        violations: list[str] = []
        cur_phase = (phase or "").strip()
        cur_risks = {str(r) for r in (risks or [])}
        if cur_phase and cur_phase in rule.blocked_phases:
            violations.append(f"{rule.message} phase={cur_phase}")
        hit_risks = sorted(cur_risks.intersection(rule.blocked_risks))
        if hit_risks:
            violations.append(f"{rule.message} risks={','.join(hit_risks)}")

        numeric_value = _to_float(value)
        if numeric_value is not None:
            if rule.min_value is not None and numeric_value < rule.min_value:
                violations.append(f"{rule.message} value {numeric_value:g} below {rule.min_value:g}")
            if rule.max_value is not None and numeric_value > rule.max_value:
                violations.append(f"{rule.message} value {numeric_value:g} above {rule.max_value:g}")
            if rule.max_abs_value is not None and abs(numeric_value) > rule.max_abs_value:
                violations.append(f"{rule.message} abs(value) {abs(numeric_value):g} above {rule.max_abs_value:g}")

        if (
            heading_delta_deg is not None
            and rule.max_heading_delta_deg is not None
            and abs(float(heading_delta_deg)) > rule.max_heading_delta_deg
        ):
            violations.append(
                f"{rule.message} heading_delta {abs(float(heading_delta_deg)):g} above {rule.max_heading_delta_deg:g}"
            )
        return violations


def load_sop_policy(base_dir: Path) -> SopPolicy:
    for path in (base_dir / "sop_policy.json", base_dir / "config" / "sop_policy.json"):
        if path.exists():
            return _load_sop_policy(path)
    return SopPolicy.default(warnings=("sop_policy.json not found; using default SOP policy.",))


def _load_sop_policy(path: Path) -> SopPolicy:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return SopPolicy.default(warnings=(f"failed to load {path.name}: {type(exc).__name__}: {exc}",))

    if not isinstance(raw, dict):
        return SopPolicy.default(warnings=(f"{path.name} must contain a JSON object; using default SOP policy.",))

    warnings: list[str] = []
    try:
        version = int(raw.get("version", 1))
    except Exception:
        version = 1
        warnings.append("invalid SOP version; using 1.")

    prompt_rules_raw = raw.get("prompt_rules", [])
    prompt_rules: tuple[str, ...]
    if isinstance(prompt_rules_raw, list):
        prompt_rules = tuple(str(item).strip() for item in prompt_rules_raw if str(item).strip())
    else:
        prompt_rules = ()
        warnings.append("prompt_rules must be a list; ignoring it.")

    action_rules: dict[str, SopActionRule] = {}
    action_rules_raw = raw.get("action_rules", {})
    if isinstance(action_rules_raw, dict):
        for name, value in action_rules_raw.items():
            if not isinstance(name, str) or not isinstance(value, dict):
                warnings.append(f"invalid SOP action rule for {name!r}; ignoring it.")
                continue
            action_rules[name] = _parse_action_rule(value)
    else:
        warnings.append("action_rules must be an object; ignoring it.")

    return SopPolicy(version=version, prompt_rules=prompt_rules, action_rules=action_rules, warnings=tuple(warnings))


def _parse_action_rule(raw: dict[str, Any]) -> SopActionRule:
    return SopActionRule(
        blocked_phases=_string_set(raw.get("blocked_phases")),
        blocked_risks=_string_set(raw.get("blocked_risks")),
        min_value=_optional_float(raw.get("min_value")),
        max_value=_optional_float(raw.get("max_value")),
        max_abs_value=_optional_float(raw.get("max_abs_value")),
        max_heading_delta_deg=_optional_float(raw.get("max_heading_delta_deg")),
        message=str(raw.get("message") or "SOP blocks this action under current conditions.").strip(),
    )


def _string_set(value: Any) -> frozenset[str]:
    if not isinstance(value, list):
        return frozenset()
    return frozenset(str(item).strip() for item in value if str(item).strip())


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None
