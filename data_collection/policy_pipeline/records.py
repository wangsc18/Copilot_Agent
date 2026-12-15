from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

RECORD_SCHEMA_VERSION = 1


def _finite(value: float, field_name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def stable_identifier(*parts: object, prefix: str = "record") -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


@dataclass(frozen=True)
class PolicyFitMetrics:
    sample_count: int
    per_channel_mae: Mapping[str, float]
    per_channel_rmse: Mapping[str, float]
    normalized_rmse: float
    direction_agreement: float
    total_variation_ratio: float
    saturation_rate: float
    completed_tick: int | None = None
    stage_boundary_error_s: float | None = None
    score: float = 0.0

    def __post_init__(self) -> None:
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative")
        for field_name in (
            "normalized_rmse",
            "direction_agreement",
            "total_variation_ratio",
            "saturation_rate",
            "score",
        ):
            _finite(getattr(self, field_name), field_name)
        if self.stage_boundary_error_s is not None:
            _finite(self.stage_boundary_error_s, "stage_boundary_error_s")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyCandidate:
    candidate_id: str
    template_id: str | None
    artifact: Mapping[str, Any]
    wire_policy: Mapping[str, Any] | None
    metrics: PolicyFitMetrics | None
    confidence: float
    accepted: bool
    rejection_reasons: tuple[str, ...] = ()
    rank: int | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        confidence = _finite(self.confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be within [0,1]")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rejection_reasons"] = list(self.rejection_reasons)
        return payload


@dataclass(frozen=True)
class CanonicalTrainingRecord:
    record_id: str
    session_id: str
    episode_id: str
    split: str
    input: Mapping[str, Any]
    target: Mapping[str, Any]
    supervision: Mapping[str, Any]
    quality: Mapping[str, Any]
    provenance: Mapping[str, Any]
    schema_version: int = RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        for field_name in ("record_id", "session_id", "episode_id"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} is required")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
