from __future__ import annotations

"""Checklist-style SOP workflow tracking.

This module complements sop_policy.py. The policy layer answers "is this
control action safe under current conditions"; the workflow layer answers
"where are we in the normal operating flow, and what should happen next".
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .copilot_core import FlightSnapshot


@dataclass(frozen=True)
class SopStep:
    id: str
    title: str
    verification: str = "confirm"
    confirmation_required: bool = True
    blocking_actions: tuple[str, ...] = ()


@dataclass(frozen=True)
class SopStage:
    id: str
    title: str
    entry_phase_hints: tuple[str, ...] = ()
    steps: tuple[SopStep, ...] = ()
    next_stage: str | None = None


@dataclass(frozen=True)
class SopWorkflow:
    version: int = 1
    stages: tuple[SopStage, ...] = ()
    warnings: tuple[str, ...] = ()

    @classmethod
    def default(cls, *, warnings: tuple[str, ...] = ()) -> "SopWorkflow":
        return cls(
            version=1,
            warnings=warnings,
            stages=(
                SopStage(
                    id="ground_hold",
                    title="Ground / Preflight",
                    entry_phase_hints=("ground_hold",),
                    next_stage="before_takeoff",
                    steps=(
                        SopStep("parking_brake_set", "Parking brake set", "park_brake_set", False),
                        SopStep("flight_controls_check", "Flight controls checked", "confirm", True),
                        SopStep("takeoff_briefing", "Takeoff briefing complete", "confirm", True),
                    ),
                ),
                SopStage(
                    id="before_takeoff",
                    title="Before Takeoff",
                    entry_phase_hints=("ground_hold",),
                    next_stage="takeoff_roll",
                    steps=(
                        SopStep("flaps_set_takeoff", "Flaps set for takeoff", "flaps_takeoff", False, ("set_throttle",)),
                        SopStep("trim_set", "Trim set for takeoff", "confirm", True, ("set_throttle",)),
                        SopStep("runway_clearance_confirmed", "Runway and takeoff clearance confirmed", "confirm", True, ("set_throttle", "release_brakes")),
                    ),
                ),
                SopStage(
                    id="takeoff_roll",
                    title="Takeoff Roll",
                    entry_phase_hints=("takeoff_roll",),
                    next_stage="initial_climb",
                    steps=(
                        SopStep("takeoff_power_set", "Takeoff power set", "throttle_takeoff", False),
                        SopStep("airspeed_alive", "Airspeed alive", "airspeed_alive", False),
                        SopStep("positive_climb", "Positive climb confirmed", "positive_climb", False, ("set_gear",)),
                    ),
                ),
                SopStage(
                    id="initial_climb",
                    title="Initial Climb",
                    entry_phase_hints=("initial_climb",),
                    next_stage="cruise",
                    steps=(
                        SopStep("gear_up_if_applicable", "Gear up if applicable", "gear_up_or_fixed", False),
                        SopStep("climb_power_set", "Climb power set", "confirm", True),
                        SopStep("climb_path_stable", "Climb path stable", "stable_climb", False),
                    ),
                ),
                SopStage(
                    id="cruise",
                    title="Cruise",
                    entry_phase_hints=("cruise",),
                    next_stage="approach",
                    steps=(
                        SopStep("cruise_power_set", "Cruise power set", "confirm", True),
                        SopStep("navigation_checked", "Navigation checked", "confirm", True),
                        SopStep("descent_briefing", "Descent and approach briefing complete", "confirm", True),
                    ),
                ),
                SopStage(
                    id="approach",
                    title="Approach",
                    entry_phase_hints=("approach",),
                    next_stage="landing_roll",
                    steps=(
                        SopStep("approach_briefing_complete", "Approach briefing complete", "confirm", True, ("set_flaps", "set_gear")),
                        SopStep("landing_gear_down", "Landing gear down", "gear_down", False),
                        SopStep("landing_flaps_set", "Landing flaps set", "flaps_landing", False),
                        SopStep("stable_approach", "Stable approach confirmed", "stable_approach", False),
                    ),
                ),
                SopStage(
                    id="landing_roll",
                    title="Landing Roll",
                    entry_phase_hints=("landing_roll",),
                    next_stage="after_landing",
                    steps=(
                        SopStep("aircraft_decelerating", "Aircraft decelerating", "decelerating_on_ground", False),
                        SopStep("runway_vacated", "Runway vacated", "confirm", True),
                    ),
                ),
                SopStage(
                    id="after_landing",
                    title="After Landing",
                    entry_phase_hints=("ground_hold",),
                    next_stage=None,
                    steps=(
                        SopStep("flaps_retracted", "Flaps retracted", "flaps_up", False),
                        SopStep("after_landing_checklist", "After landing checklist complete", "confirm", True),
                    ),
                ),
            ),
        )


@dataclass
class SopWorkflowState:
    stage_id: str
    completed_steps: dict[str, set[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class SopWorkflowReport:
    stage_id: str
    stage_title: str
    active_step_id: str | None
    active_step_title: str | None
    completed_step_ids: tuple[str, ...]
    next_step_id: str | None
    next_step_title: str | None
    next_stage_id: str | None
    next_stage_title: str | None
    warnings: tuple[str, ...] = ()

    def to_prompt_dict(self) -> dict[str, Any]:
        return asdict(self)


class SopWorkflowEngine:
    def __init__(self, workflow: SopWorkflow | None = None) -> None:
        self.workflow = workflow or SopWorkflow.default()
        self._stages = {stage.id: stage for stage in self.workflow.stages}
        first_stage = self.workflow.stages[0].id if self.workflow.stages else "unknown"
        self.state = SopWorkflowState(stage_id=first_stage)

    def confirm_step(self, step_id: str, *, stage_id: str | None = None) -> bool:
        target_stage = stage_id or self.state.stage_id
        if target_stage not in self._stages:
            return False
        if not any(step.id == step_id for step in self._stages[target_stage].steps):
            return False
        self.state.completed_steps.setdefault(target_stage, set()).add(step_id)
        return True

    def infer_report(self, situation: Any, latest: FlightSnapshot) -> SopWorkflowReport:
        phase = str(getattr(situation, "phase", "") or "")
        inferred_stage = self._stage_for_phase(phase)
        if inferred_stage is not None and inferred_stage != self.state.stage_id:
            self.state.stage_id = self._advance_only(self.state.stage_id, inferred_stage)

        stage = self._stages.get(self.state.stage_id) or next(iter(self._stages.values()))
        completed = set(self.state.completed_steps.get(stage.id, set()))
        for step in stage.steps:
            if not step.confirmation_required and self._verify(step.verification, latest, situation):
                completed.add(step.id)
        self.state.completed_steps[stage.id] = completed

        active = next((step for step in stage.steps if step.id not in completed), None)
        if active is None and stage.next_stage in self._stages:
            next_stage = self._stages[stage.next_stage]
            next_step = next_stage.steps[0] if next_stage.steps else None
        else:
            next_stage = self._stages.get(stage.next_stage or "")
            next_step = None

        return SopWorkflowReport(
            stage_id=stage.id,
            stage_title=stage.title,
            active_step_id=None if active is None else active.id,
            active_step_title=None if active is None else active.title,
            completed_step_ids=tuple(sorted(completed)),
            next_step_id=None if next_step is None else next_step.id,
            next_step_title=None if next_step is None else next_step.title,
            next_stage_id=None if next_stage is None else next_stage.id,
            next_stage_title=None if next_stage is None else next_stage.title,
            warnings=self.workflow.warnings,
        )

    def check_action(self, action_name: str, report: SopWorkflowReport | None = None) -> list[str]:
        stage = self._stages.get((report.stage_id if report else self.state.stage_id))
        if stage is None:
            return []
        completed = set(report.completed_step_ids if report else self.state.completed_steps.get(stage.id, set()))
        violations: list[str] = []
        for step in stage.steps:
            if step.id in completed:
                continue
            if action_name in step.blocking_actions:
                violations.append(f"workflow requires '{step.title}' before {action_name}")
        return violations

    def _stage_for_phase(self, phase: str) -> str | None:
        for stage in self.workflow.stages:
            if phase in stage.entry_phase_hints:
                return stage.id
        return None

    def _advance_only(self, current: str, target: str) -> str:
        order = [stage.id for stage in self.workflow.stages]
        try:
            return target if order.index(target) >= order.index(current) else current
        except ValueError:
            return current

    @staticmethod
    def _verify(name: str, latest: FlightSnapshot, situation: Any) -> bool:
        phase = str(getattr(situation, "phase", "") or "")
        risks = set(getattr(situation, "risks", None) or [])
        if name == "park_brake_set":
            return latest.park_brake_ratio > 0.1
        if name == "flaps_takeoff":
            return 0.05 <= latest.flaps_ratio <= 0.5
        if name == "throttle_takeoff":
            return latest.throttle_used_ratio > 0.6
        if name == "airspeed_alive":
            return latest.airspeed_kts > 30 or latest.ground_speed_kts > 30
        if name == "positive_climb":
            return latest.vertical_speed_fpm > 250 and phase in {"takeoff_roll", "initial_climb"}
        if name == "gear_up_or_fixed":
            return latest.gear_ratio < 0.2 or phase == "initial_climb"
        if name == "stable_climb":
            return latest.vertical_speed_fpm > 200 and not risks
        if name == "gear_down":
            return latest.gear_ratio > 0.8
        if name == "flaps_landing":
            return latest.flaps_ratio > 0.4
        if name == "stable_approach":
            return phase == "approach" and "unstable_approach" not in risks
        if name == "decelerating_on_ground":
            return phase == "landing_roll" and latest.ground_speed_kts < 60
        if name == "flaps_up":
            return latest.flaps_ratio <= 0.05
        return False


def load_sop_workflow(base_dir: Path) -> SopWorkflow:
    for path in (base_dir / "sop_workflow.json", base_dir / "config" / "sop_workflow.json"):
        if path.exists():
            return _load_sop_workflow(path)
    return SopWorkflow.default(warnings=("sop_workflow.json not found; using default SOP workflow.",))


def _load_sop_workflow(path: Path) -> SopWorkflow:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return SopWorkflow.default(warnings=(f"failed to load {path.name}: {type(exc).__name__}: {exc}",))
    if not isinstance(raw, dict):
        return SopWorkflow.default(warnings=(f"{path.name} must contain a JSON object; using default SOP workflow.",))
    try:
        version = int(raw.get("version", 1))
    except Exception:
        version = 1
    stages_raw = raw.get("stages", [])
    if not isinstance(stages_raw, list):
        return SopWorkflow.default(warnings=("sop_workflow stages must be a list; using default SOP workflow.",))
    stages: list[SopStage] = []
    warnings: list[str] = []
    for item in stages_raw:
        if not isinstance(item, dict):
            warnings.append("invalid SOP workflow stage; ignoring it.")
            continue
        stage_id = str(item.get("id") or "").strip()
        if not stage_id:
            warnings.append("SOP workflow stage missing id; ignoring it.")
            continue
        steps = tuple(_parse_step(step) for step in item.get("steps", []) if isinstance(step, dict))
        stages.append(
            SopStage(
                id=stage_id,
                title=str(item.get("title") or stage_id).strip(),
                entry_phase_hints=_string_tuple(item.get("entry_phase_hints")),
                steps=steps,
                next_stage=None if item.get("next_stage") is None else str(item.get("next_stage")).strip(),
            )
        )
    if not stages:
        return SopWorkflow.default(warnings=("sop_workflow has no valid stages; using default SOP workflow.",))
    return SopWorkflow(version=version, stages=tuple(stages), warnings=tuple(warnings))


def _parse_step(raw: dict[str, Any]) -> SopStep:
    step_id = str(raw.get("id") or "").strip()
    return SopStep(
        id=step_id,
        title=str(raw.get("title") or step_id).strip(),
        verification=str(raw.get("verification") or "confirm").strip(),
        confirmation_required=bool(raw.get("confirmation_required", True)),
        blocking_actions=_string_tuple(raw.get("blocking_actions")),
    )


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())
