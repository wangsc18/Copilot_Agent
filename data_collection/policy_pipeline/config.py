"""Versioned configuration for the offline policy-data pipeline.

The values in this module are deliberately aircraft- and scenario-agnostic.  A
site or aircraft profile may override them, but segmentation code must not hide
thresholds in procedural branches.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Thresholds shared by causal context building and decision segmentation."""

    version: str = "policy-pipeline-v1"

    # Model-visible state history.  Values are kept ordered for deterministic
    # serialization and cache keys.
    summary_horizons_s: tuple[float, ...] = (2.0, 5.0, 10.0, 30.0)
    dialogue_lookback_s: float = 30.0
    observable_event_lookback_s: float = 30.0

    # Boundary consolidation and episode sizing.
    boundary_merge_window_s: float = 0.30
    boundary_debounce_s: float = 0.75
    min_episode_duration_s: float = 1.0
    max_episode_duration_s: float = 20.0

    # Continuous-control change detection.  Each channel is normalized by its
    # robust observed scale before vector differences are combined.
    control_change_history_s: float = 3.0
    control_change_mad_multiplier: float = 6.0
    control_change_min_norm: float = 0.10
    control_scale_floor: float = 0.02
    control_change_min_samples: int = 6

    # Configuration controls are detected independently and exactly, subject
    # only to a tiny tolerance for parsed floating point values.
    configuration_change_epsilon: float = 1e-9

    # A transition into a low-variation interval is useful as a weak boundary
    # and as a source of no-action/continuation candidates.
    steady_window_s: float = 2.0
    steady_normalized_mad: float = 0.015
    steady_min_samples: int = 5
    steady_candidate_spacing_s: float = 5.0
    continuation_candidate_interval_s: float = 5.0
    no_action_min_stable_s: float = 3.0

    # Template induction and teacher-forced reconstruction.  These thresholds
    # control whether an automatically inferred label is accepted for SFT or
    # routed to review; they do not assert simulator-causal correctness.
    target_tail_window_s: float = 2.0
    altitude_change_threshold_ft: float = 60.0
    airspeed_change_threshold_kts: float = 5.0
    heading_change_threshold_deg: float = 8.0
    vertical_speed_active_fpm: float = 150.0
    maximum_normalized_rmse: float = 0.35
    minimum_direction_agreement: float = 0.35
    minimum_policy_fit_score: float = 0.62
    minimum_candidate_margin: float = 0.04
    minimum_boundary_confidence: float = 0.25

    # Explicit metadata wins.  These names/patterns are only a generic fallback
    # when a canonical session has no control-channel semantic metadata.
    configuration_channel_patterns: tuple[str, ...] = (
        "gear",
        "flap",
        "speedbrake",
        "spoiler",
        "park_brake",
        "parking_brake",
        "mixture_cutoff",
        "fuel_selector",
        "magneto",
    )
    ignored_control_patterns: tuple[str, ...] = (
        "timestamp",
        "elapsed",
        "valid",
    )
    phase_state_fields: tuple[str, ...] = (
        "phase",
        "flight_phase",
        "situation_phase",
    )
    stage_state_fields: tuple[str, ...] = (
        "stage",
        "stage_id",
        "workflow_stage",
    )

    # Independent evidence is combined as 1 - product(1 - confidence).
    source_confidences: tuple[tuple[str, float], ...] = (
        ("session_start", 0.35),
        ("instructor_event_start", 0.98),
        ("instructor_event_end", 0.90),
        ("dialogue_end", 0.72),
        ("sampling_gap", 1.00),
        ("configuration_change", 0.92),
        ("continuous_control_change", 0.76),
        ("phase_change", 0.84),
        ("stage_change", 0.88),
        ("control_steady_state", 0.48),
        ("max_duration_split", 0.30),
        ("continuation_candidate", 0.25),
        ("no_action_candidate", 0.30),
    )

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("version must not be empty")
        if not self.summary_horizons_s or any(
            horizon <= 0 for horizon in self.summary_horizons_s
        ):
            raise ValueError("summary_horizons_s must contain positive values")
        if tuple(sorted(set(self.summary_horizons_s))) != self.summary_horizons_s:
            raise ValueError("summary_horizons_s must be unique and increasing")
        positive_fields = (
            "dialogue_lookback_s",
            "observable_event_lookback_s",
            "boundary_debounce_s",
            "min_episode_duration_s",
            "max_episode_duration_s",
            "control_change_history_s",
            "control_scale_floor",
            "steady_window_s",
            "steady_candidate_spacing_s",
            "continuation_candidate_interval_s",
            "no_action_min_stable_s",
            "target_tail_window_s",
            "altitude_change_threshold_ft",
            "airspeed_change_threshold_kts",
            "heading_change_threshold_deg",
            "vertical_speed_active_fpm",
        )
        for name in positive_fields:
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.boundary_merge_window_s < 0:
            raise ValueError("boundary_merge_window_s must not be negative")
        if self.min_episode_duration_s > self.max_episode_duration_s:
            raise ValueError("min_episode_duration_s must not exceed max_episode_duration_s")
        if self.control_change_mad_multiplier < 0:
            raise ValueError("control_change_mad_multiplier must not be negative")
        if self.control_change_min_norm < 0 or self.steady_normalized_mad < 0:
            raise ValueError("normalized control thresholds must not be negative")
        for name in (
            "maximum_normalized_rmse",
            "minimum_direction_agreement",
            "minimum_policy_fit_score",
            "minimum_candidate_margin",
            "minimum_boundary_confidence",
        ):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if self.configuration_change_epsilon < 0:
            raise ValueError("configuration_change_epsilon must not be negative")
        if self.control_change_min_samples < 2 or self.steady_min_samples < 2:
            raise ValueError("sample thresholds must be at least two")
        for source, confidence in self.source_confidences:
            if not source or not 0.0 <= confidence <= 1.0:
                raise ValueError("source confidences must use names and values in [0, 1]")

    @property
    def max_context_horizon_s(self) -> float:
        return max(self.summary_horizons_s)

    def source_confidence(self, source: str) -> float:
        return dict(self.source_confidences).get(source, 0.25)


DEFAULT_PIPELINE_CONFIG = PipelineConfig()
