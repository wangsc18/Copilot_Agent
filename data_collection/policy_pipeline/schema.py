from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ChannelSpec:
    index: int
    name: str
    kind: str = "continuous"
    required: bool = False
    source: str | None = None
    original_name: str | None = None
    scale: float = 1.0
    offset: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TimedVectorSample:
    seq: int
    elapsed_us: int
    t_ms: int | None
    values: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class CanonicalSession:
    session_dir: Path
    session_id: str
    manifest: Mapping[str, Any]
    summary: Mapping[str, Any]
    setup: Mapping[str, Any]
    control_channels: tuple[ChannelSpec, ...]
    state_channels: tuple[ChannelSpec, ...]
    controls: tuple[TimedVectorSample, ...]
    states: tuple[TimedVectorSample, ...]
    instructor_marks: tuple[Mapping[str, Any], ...] = ()
    annotations: tuple[Mapping[str, Any], ...] = ()
    transcript: tuple[Mapping[str, Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def control_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.control_channels)

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.state_channels)


@dataclass(frozen=True)
class PolicyGrid:
    tick_hz: int
    elapsed_us: np.ndarray
    control_names: tuple[str, ...]
    state_names: tuple[str, ...]
    controls: np.ndarray
    control_valid: np.ndarray
    states: np.ndarray
    state_valid: np.ndarray
    control_channels: tuple[ChannelSpec, ...] = ()
    state_channels: tuple[ChannelSpec, ...] = ()
    state_source_elapsed_us: np.ndarray | None = None
    state_age_us: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.elapsed_us.shape[0])

    def control_dict_at(self, index: int) -> dict[str, float]:
        return {
            name: float(self.controls[index, column])
            for column, name in enumerate(self.control_names)
            if bool(self.control_valid[index, column])
        }

    def state_dict_at(self, index: int) -> dict[str, float]:
        return {
            name: float(self.states[index, column])
            for column, name in enumerate(self.state_names)
            if bool(self.state_valid[index, column])
        }

    def flight_snapshot_at(self, index: int, *, strict: bool = True):
        from .timeline import snapshot_from_values

        return snapshot_from_values(
            elapsed_us=int(self.elapsed_us[index]),
            states=self.state_dict_at(index),
            controls=self.control_dict_at(index),
            strict=strict,
        )


@dataclass(frozen=True)
class QualityIssue:
    code: str
    severity: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QualityReport:
    trainable: bool
    issues: tuple[QualityIssue, ...]
    metrics: Mapping[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> tuple[QualityIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[QualityIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")
