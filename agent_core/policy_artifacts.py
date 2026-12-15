from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .aircraft_profile import DEFAULT_REACTIVE_POLICY_TUNING, ReactivePolicyTuning
from .control_sequence import CHANNEL_LIMITS, CONTROL_CHANNELS, dequantize_controls
from .flight_policy import (
    COMPACT_WIRE_SCHEMA_VERSION,
    ConstantLaw,
    FeedbackLaw,
    FlightPolicyPlan,
    PolicyStage,
    parse_flight_policy,
)

ARTIFACT_SCHEMA_VERSION = 1
TEMPLATE_REGISTRY_SCHEMA_VERSION = 1
POLICY_COMPILER_VERSION = "policy-compiler-v1"
DEFAULT_TEMPLATE_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent
    / "policy_templates"
    / "control_primitives-v1.json"
)


def _require_object(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field_name} must be an object")
    return value


def _require_string(value: Any, field_name: str, *, maximum: int = 160) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    normalized = value.strip()
    if len(normalized) > maximum:
        raise ValueError(f"{field_name} must not exceed {maximum} characters")
    return normalized


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be a finite number")
    return result


def _frozen_parameters(raw: Mapping[str, Any]) -> Mapping[str, float | int | str | bool]:
    values: dict[str, float | int | str | bool] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ValueError("artifact parameter names must be non-empty strings")
        if isinstance(value, (dict, list, tuple)) or value is None:
            raise TypeError(f"parameters.{key} must be a scalar value")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"parameters.{key} must be finite")
        if not isinstance(value, (str, bool, int, float)):
            raise TypeError(f"parameters.{key} has an unsupported value type")
        values[key] = value
    return MappingProxyType(values)


@dataclass(frozen=True)
class TemplatePolicyArtifact:
    template_id: str
    template_version: int
    parameters: Mapping[str, float | int | str | bool]
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    kind: str = field(default="template", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "template_id": self.template_id,
            "template_version": self.template_version,
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True)
class NoActionPolicyArtifact:
    reason: str
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    kind: str = field(default="no_action", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class InlinePolicyArtifact:
    policy: Mapping[str, Any]
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    kind: str = field(default="inline", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "policy": dict(self.policy),
        }


PolicyArtifact = TemplatePolicyArtifact | NoActionPolicyArtifact | InlinePolicyArtifact


def parse_policy_artifact(raw: dict[str, Any]) -> PolicyArtifact:
    raw = _require_object(raw, "policy artifact")
    version = _require_int(raw.get("schema_version"), "schema_version")
    if version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported policy artifact schema_version")
    kind = raw.get("kind")
    if kind == "template":
        allowed = {
            "schema_version",
            "kind",
            "template_id",
            "template_version",
            "parameters",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError("unknown template artifact fields: " + ", ".join(unknown))
        template_version = _require_int(raw.get("template_version"), "template_version")
        if template_version <= 0:
            raise ValueError("template_version must be positive")
        parameters = _require_object(raw.get("parameters"), "parameters")
        return TemplatePolicyArtifact(
            template_id=_require_string(raw.get("template_id"), "template_id", maximum=80),
            template_version=template_version,
            parameters=_frozen_parameters(parameters),
        )
    if kind == "no_action":
        allowed = {"schema_version", "kind", "reason"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError("unknown no_action artifact fields: " + ", ".join(unknown))
        return NoActionPolicyArtifact(
            reason=_require_string(raw.get("reason"), "reason", maximum=240)
        )
    if kind == "inline":
        allowed = {"schema_version", "kind", "policy"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError("unknown inline artifact fields: " + ", ".join(unknown))
        policy = _require_object(raw.get("policy"), "policy")
        if policy.get("schema_version") != COMPACT_WIRE_SCHEMA_VERSION:
            raise ValueError("inline policy must use compact wire schema_version 2")
        return InlinePolicyArtifact(policy=MappingProxyType(dict(policy)))
    raise ValueError("policy artifact kind must be template, no_action, or inline")


@dataclass(frozen=True)
class _TemplateDefinition:
    template_id: str
    version: int
    owned_channels: tuple[str, ...]
    parameter_specs: Mapping[str, Mapping[str, Any]]
    policy: Mapping[str, Any]


class PolicyTemplateRegistry:
    """Loads declarative policies without evaluating model-authored code."""

    def __init__(self, raw: dict[str, Any]) -> None:
        raw = _require_object(raw, "template registry")
        allowed = {
            "schema_version",
            "registry_id",
            "templates",
            "calibrations",
            "tuning_compatibility",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError("unknown template registry fields: " + ", ".join(unknown))
        version = _require_int(raw.get("schema_version"), "registry.schema_version")
        if version != TEMPLATE_REGISTRY_SCHEMA_VERSION:
            raise ValueError("unsupported template registry schema_version")
        self.registry_id = _require_string(raw.get("registry_id"), "registry.registry_id")

        templates_raw = raw.get("templates")
        if not isinstance(templates_raw, list) or not templates_raw:
            raise ValueError("registry.templates must be a non-empty array")
        definitions: dict[str, _TemplateDefinition] = {}
        for index, item in enumerate(templates_raw):
            item = _require_object(item, f"registry.templates[{index}]")
            if set(item) != {
                "template_id",
                "version",
                "owned_channels",
                "parameters",
                "policy",
            }:
                raise ValueError(f"registry.templates[{index}] fields are invalid")
            template_id = _require_string(
                item.get("template_id"), f"registry.templates[{index}].template_id", maximum=80
            )
            if template_id in definitions:
                raise ValueError(f"duplicate template_id: {template_id}")
            template_version = _require_int(
                item.get("version"), f"registry.templates[{index}].version"
            )
            if template_version <= 0:
                raise ValueError(f"template {template_id} version must be positive")
            owned_channels_raw = item.get("owned_channels")
            if not isinstance(owned_channels_raw, list) or not owned_channels_raw:
                raise ValueError(
                    f"template {template_id}.owned_channels must be a non-empty array"
                )
            owned_channels = tuple(owned_channels_raw)
            if (
                any(not isinstance(channel, str) for channel in owned_channels)
                or len(set(owned_channels)) != len(owned_channels)
                or bool(set(owned_channels) - set(CONTROL_CHANNELS))
            ):
                raise ValueError(f"template {template_id}.owned_channels are invalid")
            specs = _require_object(
                item.get("parameters"), f"registry.templates[{index}].parameters"
            )
            normalized_specs: dict[str, Mapping[str, Any]] = {}
            for name, spec in specs.items():
                normalized_specs[name] = MappingProxyType(
                    self._validate_parameter_spec(template_id, name, spec)
                )
            definitions[template_id] = _TemplateDefinition(
                template_id=template_id,
                version=template_version,
                owned_channels=owned_channels,
                parameter_specs=MappingProxyType(normalized_specs),
                policy=MappingProxyType(
                    dict(_require_object(item.get("policy"), f"template {template_id}.policy"))
                ),
            )

        calibrations_raw = _require_object(raw.get("calibrations"), "registry.calibrations")
        calibrations: dict[str, Mapping[str, Mapping[str, Any]]] = {}
        for tuning_id, per_template_raw in calibrations_raw.items():
            per_template = _require_object(
                per_template_raw, f"registry.calibrations.{tuning_id}"
            )
            unknown_templates = sorted(set(per_template) - set(definitions))
            if unknown_templates:
                raise ValueError(
                    f"calibration {tuning_id} references unknown templates: "
                    + ", ".join(unknown_templates)
                )
            calibrations[tuning_id] = MappingProxyType(
                {
                    template_id: MappingProxyType(
                        dict(
                            _require_object(
                                values,
                                f"registry.calibrations.{tuning_id}.{template_id}",
                            )
                        )
                    )
                    for template_id, values in per_template.items()
                }
            )
        compatibility_raw = _require_object(
            raw.get("tuning_compatibility", {}),
            "registry.tuning_compatibility",
        )
        tuning_compatibility: dict[str, tuple[str, ...]] = {}
        for tuning_id, compatibility_value in compatibility_raw.items():
            normalized_tuning_id = _require_string(
                tuning_id,
                "registry.tuning_compatibility tuning_id",
            )
            if normalized_tuning_id != tuning_id:
                raise ValueError("tuning compatibility IDs must not contain whitespace")
            if tuning_id not in calibrations:
                raise ValueError(
                    f"tuning compatibility references unknown calibration: {tuning_id}"
                )
            compatibility = _require_object(
                compatibility_value,
                f"registry.tuning_compatibility.{tuning_id}",
            )
            if set(compatibility) != {"aircraft_icao"}:
                raise ValueError(
                    f"registry.tuning_compatibility.{tuning_id} fields are invalid"
                )
            aircraft_icao_raw = compatibility["aircraft_icao"]
            if not isinstance(aircraft_icao_raw, list) or not aircraft_icao_raw:
                raise ValueError(
                    f"registry.tuning_compatibility.{tuning_id}.aircraft_icao "
                    "must be a non-empty array"
                )
            aircraft_icaos = tuple(
                _require_string(
                    value,
                    f"registry.tuning_compatibility.{tuning_id}.aircraft_icao[{index}]",
                    maximum=32,
                ).upper()
                for index, value in enumerate(aircraft_icao_raw)
            )
            if len(set(aircraft_icaos)) != len(aircraft_icaos):
                raise ValueError(
                    f"registry.tuning_compatibility.{tuning_id}.aircraft_icao "
                    "contains duplicates"
                )
            tuning_compatibility[tuning_id] = aircraft_icaos
        self._definitions = MappingProxyType(definitions)
        self._calibrations = MappingProxyType(calibrations)
        self._tuning_compatibility = MappingProxyType(tuning_compatibility)

    @staticmethod
    def _validate_parameter_spec(
        template_id: str, name: str, raw: Any
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name:
            raise ValueError(f"template {template_id} has an invalid parameter name")
        spec = _require_object(raw, f"template {template_id}.parameters.{name}")
        allowed = {"type", "minimum", "maximum", "enum"}
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise ValueError(
                f"template {template_id} parameter {name} has unknown fields: "
                + ", ".join(unknown)
            )
        value_type = spec.get("type")
        if value_type not in {"number", "integer", "string", "boolean"}:
            raise ValueError(f"template {template_id} parameter {name} has invalid type")
        if value_type in {"number", "integer"}:
            if "minimum" not in spec or "maximum" not in spec:
                raise ValueError(
                    f"template {template_id} numeric parameter {name} requires bounds"
                )
            minimum = _finite_number(spec["minimum"], f"parameters.{name}.minimum")
            maximum = _finite_number(spec["maximum"], f"parameters.{name}.maximum")
            if minimum > maximum:
                raise ValueError(f"template {template_id} parameter {name} bounds are invalid")
        if "enum" in spec and (not isinstance(spec["enum"], list) or not spec["enum"]):
            raise ValueError(f"template {template_id} parameter {name} enum is invalid")
        return dict(spec)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TEMPLATE_REGISTRY_PATH) -> PolicyTemplateRegistry:
        registry_path = Path(path)
        try:
            raw = json.loads(registry_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid policy template JSON: {registry_path}") from exc
        return cls(raw)

    @property
    def template_ids(self) -> tuple[str, ...]:
        return tuple(self._definitions)

    def template_version(self, template_id: str) -> int:
        definition = self._definitions.get(template_id)
        if definition is None:
            raise ValueError(f"unknown policy template: {template_id}")
        return definition.version

    def parameter_specs(self, template_id: str) -> Mapping[str, Mapping[str, Any]]:
        definition = self._definitions.get(template_id)
        if definition is None:
            raise ValueError(f"unknown policy template: {template_id}")
        return definition.parameter_specs

    def owned_channels(self, template_id: str) -> tuple[str, ...]:
        definition = self._definitions.get(template_id)
        if definition is None:
            raise ValueError(f"unknown policy template: {template_id}")
        return definition.owned_channels

    def compatible_aircraft_icaos(self, tuning_id: str) -> tuple[str, ...]:
        """Return explicitly approved ICAO types for one runtime tuning."""

        return self._tuning_compatibility.get(tuning_id, ())

    def supports_aircraft(self, tuning_id: str, aircraft_icao: Any) -> bool:
        """Fail closed unless the registry explicitly binds tuning to aircraft."""

        if not isinstance(aircraft_icao, str) or not aircraft_icao.strip():
            return False
        return aircraft_icao.strip().upper() in self.compatible_aircraft_icaos(tuning_id)

    def render(
        self,
        artifact: TemplatePolicyArtifact,
        *,
        tuning_id: str,
        tick_hz: int = 10,
    ) -> dict[str, Any]:
        definition = self._definitions.get(artifact.template_id)
        if definition is None:
            raise ValueError(f"unknown policy template: {artifact.template_id}")
        if artifact.template_version != definition.version:
            raise ValueError(
                f"template {artifact.template_id} requires version {definition.version}"
            )
        self._validate_parameters(definition, artifact.parameters)
        per_tuning = self._calibrations.get(tuning_id)
        if per_tuning is None or artifact.template_id not in per_tuning:
            raise ValueError(
                f"template {artifact.template_id} has no calibration for tuning {tuning_id}"
            )
        calibration = per_tuning[artifact.template_id]
        rendered = self._render_value(
            dict(definition.policy),
            slots=artifact.parameters,
            calibration=calibration,
            tick_hz=tick_hz,
            field_name=f"template.{artifact.template_id}.policy",
        )
        return _require_object(rendered, "rendered policy")

    @staticmethod
    def _validate_parameters(
        definition: _TemplateDefinition,
        parameters: Mapping[str, Any],
    ) -> None:
        expected = set(definition.parameter_specs)
        missing = sorted(expected - set(parameters))
        unknown = sorted(set(parameters) - expected)
        if missing:
            raise ValueError(
                f"template {definition.template_id} missing parameters: " + ", ".join(missing)
            )
        if unknown:
            raise ValueError(
                f"template {definition.template_id} has unknown parameters: "
                + ", ".join(unknown)
            )
        for name, spec in definition.parameter_specs.items():
            value = parameters[name]
            value_type = spec["type"]
            if value_type == "number":
                normalized: Any = _finite_number(value, f"parameters.{name}")
            elif value_type == "integer":
                normalized = _require_int(value, f"parameters.{name}")
            elif value_type == "string":
                if not isinstance(value, str):
                    raise TypeError(f"parameters.{name} must be a string")
                normalized = value
            else:
                if not isinstance(value, bool):
                    raise TypeError(f"parameters.{name} must be a boolean")
                normalized = value
            if value_type in {"number", "integer"} and not (
                float(spec["minimum"]) <= float(normalized) <= float(spec["maximum"])
            ):
                raise ValueError(
                    f"parameters.{name} outside [{spec['minimum']},{spec['maximum']}]"
                )
            if "enum" in spec and normalized not in spec["enum"]:
                raise ValueError(f"parameters.{name} is not an allowed value")

    @classmethod
    def _render_value(
        cls,
        value: Any,
        *,
        slots: Mapping[str, Any],
        calibration: Mapping[str, Any],
        tick_hz: int,
        field_name: str,
    ) -> Any:
        if isinstance(value, dict):
            if set(value) == {"$slot"}:
                name = value["$slot"]
                if name not in slots:
                    raise ValueError(f"{field_name} references unknown slot {name!r}")
                return slots[name]
            if set(value) == {"$calibration"}:
                name = value["$calibration"]
                if name not in calibration:
                    raise ValueError(f"{field_name} references missing calibration {name!r}")
                return calibration[name]
            if set(value) == {"$ticks"}:
                name = value["$ticks"]
                if name not in slots:
                    raise ValueError(f"{field_name} references unknown duration slot {name!r}")
                seconds = _finite_number(slots[name], f"parameters.{name}")
                ticks = int(
                    Decimal(str(seconds * tick_hz)).quantize(
                        Decimal(1), rounding=ROUND_HALF_UP
                    )
                )
                return max(1, ticks)
            return {
                key: cls._render_value(
                    child,
                    slots=slots,
                    calibration=calibration,
                    tick_hz=tick_hz,
                    field_name=f"{field_name}.{key}",
                )
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [
                cls._render_value(
                    child,
                    slots=slots,
                    calibration=calibration,
                    tick_hz=tick_hz,
                    field_name=f"{field_name}[{index}]",
                )
                for index, child in enumerate(value)
            ]
        return value


def _feedback_to_compact_dict(
    law: FeedbackLaw,
    *,
    baseline: float,
    tuning: ReactivePolicyTuning,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "kind": "feedback",
        "state": law.state,
        "target": law.target,
        "kp": law.kp,
        "min": law.output_min,
        "max": law.output_max,
    }
    if law.ki != 0.0:
        payload["ki"] = law.ki
    if law.kd != 0.0:
        payload["kd"] = law.kd
    if law.bias != baseline:
        payload["bias"] = law.bias
    if law.integral_limit != 1000.0:
        payload["integral_limit"] = law.integral_limit
    if law.error_mode != "linear":
        payload["error_mode"] = law.error_mode
    if law.deadband != tuning.default_deadbands_by_state[law.state]:
        payload["deadband"] = law.deadband
    if law.slew_rate is not None:
        payload["slew_rate"] = law.slew_rate
    return payload


def _derive_baseline(plan: FlightPolicyPlan) -> list[float | int]:
    baseline: list[float | int] = []
    first_stage = plan.stages[0]
    for channel in CONTROL_CHANNELS:
        law = first_stage.controls[channel]
        value = law.value if isinstance(law, ConstantLaw) else law.bias
        baseline.append(value)
    return baseline


def _stage_to_compact_dict(
    stage: PolicyStage,
    *,
    baseline: Mapping[str, float | int],
    tuning: ReactivePolicyTuning,
) -> dict[str, Any]:
    controls: dict[str, Any] = {}
    for channel in CONTROL_CHANNELS:
        law = stage.controls[channel]
        if isinstance(law, ConstantLaw):
            if law.value != baseline[channel]:
                controls[channel] = law.value
        else:
            controls[channel] = _feedback_to_compact_dict(
                law,
                baseline=float(baseline[channel]),
                tuning=tuning,
            )
    payload: dict[str, Any] = {
        "name": stage.name,
        "controls": controls,
    }
    if stage.duration_ticks is not None:
        payload["duration_ticks"] = stage.duration_ticks
    else:
        payload["until"] = {
            "mode": stage.condition_mode,
            "conditions": [condition.to_dict() for condition in stage.conditions],
        }
        payload["timeout_ticks"] = stage.timeout_ticks
    return payload


def canonical_compact_policy(
    policy: dict[str, Any] | FlightPolicyPlan,
    tuning: ReactivePolicyTuning | None = None,
) -> dict[str, Any]:
    """Return a deterministic compact-v2 policy without a runtime plan_id."""

    resolved_tuning = DEFAULT_REACTIVE_POLICY_TUNING if tuning is None else tuning
    plan = policy if isinstance(policy, FlightPolicyPlan) else parse_flight_policy(policy, resolved_tuning)
    if plan.tuning_id != resolved_tuning.tuning_id:
        raise ValueError(
            f"policy tuning {plan.tuning_id} does not match {resolved_tuning.tuning_id}"
        )
    baseline_values = (
        _derive_baseline(plan)
        if isinstance(policy, FlightPolicyPlan)
        or policy.get("schema_version") != COMPACT_WIRE_SCHEMA_VERSION
        else list(policy["baseline"])
    )
    baseline = dict(zip(CONTROL_CHANNELS, baseline_values, strict=True))
    compact = {
        "schema_version": COMPACT_WIRE_SCHEMA_VERSION,
        "tick_hz": plan.tick_hz,
        "name": plan.name,
        "baseline": baseline_values,
        "stages": [
            _stage_to_compact_dict(stage, baseline=baseline, tuning=resolved_tuning)
            for stage in plan.stages
        ],
        "on_complete": list(dequantize_controls(plan.on_complete).values()),
        "on_timeout": list(dequantize_controls(plan.on_timeout).values()),
    }
    # The second parse catches serializer mistakes and profile-incompatible values.
    parse_flight_policy(compact, resolved_tuning)
    return compact


def serialize_compact_policy(
    policy: dict[str, Any] | FlightPolicyPlan,
    tuning: ReactivePolicyTuning | None = None,
) -> str:
    return json.dumps(
        canonical_compact_policy(policy, tuning),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _normalize_native_controls(
    controls: Mapping[str, Any] | Sequence[Any],
    *,
    field_name: str,
) -> list[float | int]:
    if isinstance(controls, Mapping):
        missing = [channel for channel in CONTROL_CHANNELS if channel not in controls]
        unknown = sorted(set(controls) - set(CONTROL_CHANNELS))
        if missing:
            raise ValueError(f"{field_name} missing channels: " + ", ".join(missing))
        if unknown:
            raise ValueError(f"{field_name} has unknown channels: " + ", ".join(unknown))
        raw_values = [controls[channel] for channel in CONTROL_CHANNELS]
    elif isinstance(controls, Sequence) and not isinstance(
        controls, (str, bytes, bytearray)
    ):
        if len(controls) != len(CONTROL_CHANNELS):
            raise ValueError(
                f"{field_name} must contain exactly {len(CONTROL_CHANNELS)} values"
            )
        raw_values = list(controls)
    else:
        raise TypeError(f"{field_name} must be a control mapping or eight-value vector")

    normalized: list[float | int] = []
    for index, (channel, raw) in enumerate(
        zip(CONTROL_CHANNELS, raw_values, strict=True)
    ):
        value = _finite_number(raw, f"{field_name}.{channel}")
        lo, hi = CHANNEL_LIMITS[index]
        minimum = lo / 100.0 if index < 6 else float(lo)
        maximum = hi / 100.0 if index < 6 else float(hi)
        if not minimum <= value <= maximum:
            raise ValueError(
                f"{field_name}.{channel} outside [{minimum},{maximum}]"
            )
        if index >= 6:
            if value not in {0.0, 1.0}:
                raise ValueError(f"{field_name}.{channel} must be 0 or 1")
            normalized.append(int(value))
        else:
            normalized.append(value)
    return normalized


def _bind_template_baseline(
    policy: dict[str, Any],
    *,
    baseline_controls: Mapping[str, Any] | Sequence[Any],
    owned_channels: Sequence[str],
) -> dict[str, Any]:
    calibrated_baseline = _normalize_native_controls(
        policy["baseline"],
        field_name="template baseline",
    )
    baseline = _normalize_native_controls(
        baseline_controls,
        field_name="baseline_controls",
    )
    owned = set(owned_channels)
    for stage in policy.get("stages", []):
        controls = stage.get("controls", {})
        for channel, law in controls.items():
            if (
                channel in owned
                and isinstance(law, dict)
                and law.get("kind") == "feedback"
                and "bias" not in law
            ):
                law["bias"] = calibrated_baseline[CONTROL_CHANNELS.index(channel)]
    policy["baseline"] = baseline
    for terminal_name in ("on_complete", "on_timeout"):
        calibrated = _normalize_native_controls(
            policy[terminal_name],
            field_name=terminal_name,
        )
        policy[terminal_name] = [
            calibrated[index] if channel in owned else baseline[index]
            for index, channel in enumerate(CONTROL_CHANNELS)
        ]
    return policy


class PolicyCompiler:
    def __init__(
        self,
        registry: PolicyTemplateRegistry | None = None,
        tuning: ReactivePolicyTuning | None = None,
    ) -> None:
        self.registry = registry or PolicyTemplateRegistry.load()
        self.tuning = DEFAULT_REACTIVE_POLICY_TUNING if tuning is None else tuning

    def compile_wire(
        self,
        artifact: PolicyArtifact | dict[str, Any],
        *,
        baseline_controls: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> dict[str, Any] | None:
        parsed = parse_policy_artifact(artifact) if isinstance(artifact, dict) else artifact
        if isinstance(parsed, NoActionPolicyArtifact):
            return None
        if isinstance(parsed, TemplatePolicyArtifact):
            rendered = self.registry.render(
                parsed,
                tuning_id=self.tuning.tuning_id,
                tick_hz=10,
            )
            if baseline_controls is not None:
                rendered = _bind_template_baseline(
                    rendered,
                    baseline_controls=baseline_controls,
                    owned_channels=self.registry.owned_channels(parsed.template_id),
                )
        elif isinstance(parsed, InlinePolicyArtifact):
            if baseline_controls is not None:
                raise ValueError(
                    "baseline_controls is only valid for template policy artifacts"
                )
            rendered = dict(parsed.policy)
        else:
            raise TypeError("unsupported policy artifact")
        return canonical_compact_policy(rendered, self.tuning)

    def compile(
        self,
        artifact: PolicyArtifact | dict[str, Any],
        *,
        baseline_controls: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> FlightPolicyPlan | None:
        wire = self.compile_wire(artifact, baseline_controls=baseline_controls)
        return None if wire is None else parse_flight_policy(wire, self.tuning)
