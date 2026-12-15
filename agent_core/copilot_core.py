from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .navigation_context import build_navigation_context, compact_snapshot


class ControlMode(str, Enum):
    # advisory: 仅建议，不执行
    # assisted: 人机协同执行（当前工具调用默认）
    # supervised_auto: 监督式自动执行（后续可扩展）
    ADVISORY = "advisory"
    ASSISTED = "assisted"
    SUPERVISED_AUTO = "supervised_auto"


class ActionType(str, Enum):
    # 统一的动作类型枚举，供 LLM 工具、Guard 和 Executor 共享
    SET_THROTTLE = "set_throttle"
    SET_ROLL_CMD = "set_roll_cmd"
    SET_PITCH_CMD = "set_pitch_cmd"
    SET_RUDDER_CMD = "set_rudder_cmd"
    SET_SPEEDBRAKE = "set_speedbrake"
    SET_GEAR = "set_gear"
    SET_FLAPS = "set_flaps"
    RELEASE_BRAKES = "release_brakes"
    SET_PARK_BRAKE = "set_park_brake"


@dataclass
class FlightSnapshot:
    timestamp_s: float
    altitude_ft: float | None
    altitude_msl_m: float | None
    airspeed_kts: float | None
    ground_speed_kts: float | None
    vertical_speed_fpm: float | None
    pitch_deg: float
    roll_deg: float
    heading_true_deg: float
    gear_ratio: float | None
    throttle_cmd: float | None
    throttle_used_ratio: float | None
    flaps_ratio: float | None
    speedbrake_ratio: float | None
    park_brake_ratio: float | None
    left_brake_ratio: float | None
    right_brake_ratio: float | None
    wind_speed_kt: float | None = None
    wind_direction_deg: float | None = None
    radio_altitude_ft: float | None = None
    on_ground_any: float | None = None
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    heading_magnetic_deg: float | None = None
    roll_rate_deg_s: float | None = None
    pitch_rate_deg_s: float | None = None
    yaw_rate_deg_s: float | None = None
    angle_of_attack_deg: float | None = None
    sideslip_deg: float | None = None
    flight_path_pitch_deg: float | None = None
    flight_path_heading_deg: float | None = None
    true_airspeed_m_s: float | None = None
    normal_load_g: float | None = None
    axial_load_g: float | None = None
    side_load_g: float | None = None
    pitch_control_ratio: float | None = None
    roll_control_ratio: float | None = None
    yaw_control_ratio: float | None = None
    actual_elevator_deg: float | None = None
    actual_left_aileron_deg: float | None = None
    actual_right_aileron_deg: float | None = None
    actual_rudder_deg: float | None = None
    actual_flap_ratio: float | None = None
    actual_speedbrake_ratio: float | None = None
    elevator_trim_ratio: float | None = None
    aileron_trim_ratio: float | None = None
    rudder_trim_ratio: float | None = None
    sim_running_time_s: float | None = None
    flight_time_s: float | None = None
    sim_paused: float | None = None
    sim_in_replay: float | None = None
    sim_speed_actual: float | None = None
    hsi_source_select: float | None = None
    nav1_active_frequency_10hz: float | None = None
    nav1_standby_frequency_10hz: float | None = None
    nav1_power: float | None = None
    nav1_station_id: str | None = None
    nav1_navaid_type: float | None = None
    nav1_course_deg_mag: float | None = None
    nav1_bearing_deg_mag: float | None = None
    nav1_relative_bearing_deg: float | None = None
    nav1_from_to: float | None = None
    nav1_lateral_deviation_dots: float | None = None
    nav1_vertical_deviation_dots: float | None = None
    nav1_horizontal_signal: float | None = None
    nav1_vertical_signal: float | None = None
    nav1_glideslope_flag: float | None = None
    nav1_has_dme: float | None = None
    nav1_dme_distance_nm: float | None = None
    nav2_active_frequency_10hz: float | None = None
    nav2_standby_frequency_10hz: float | None = None
    nav2_power: float | None = None
    nav2_station_id: str | None = None
    nav2_navaid_type: float | None = None
    nav2_course_deg_mag: float | None = None
    nav2_bearing_deg_mag: float | None = None
    nav2_relative_bearing_deg: float | None = None
    nav2_from_to: float | None = None
    nav2_lateral_deviation_dots: float | None = None
    nav2_vertical_deviation_dots: float | None = None
    nav2_horizontal_signal: float | None = None
    nav2_vertical_signal: float | None = None
    nav2_glideslope_flag: float | None = None
    nav2_has_dme: float | None = None
    nav2_dme_distance_nm: float | None = None
    adf1_active_frequency_khz: float | None = None
    adf1_standby_frequency_khz: float | None = None
    adf1_active_frequency_10hz: float | None = None
    adf1_standby_frequency_10hz: float | None = None
    adf1_power: float | None = None
    adf1_station_id: str | None = None
    adf1_card_heading_deg_mag: float | None = None
    adf1_bearing_deg_mag: float | None = None
    adf1_relative_bearing_deg: float | None = None
    gps1_station_id: str | None = None
    gps1_power: float | None = None
    gps1_course_deg_mag: float | None = None
    gps1_bearing_deg_mag: float | None = None
    gps1_relative_bearing_deg: float | None = None
    gps1_from_to: float | None = None
    gps1_lateral_deviation_dots: float | None = None
    gps1_vertical_deviation_dots: float | None = None
    gps1_has_vertical_guidance: float | None = None
    gps1_has_dme: float | None = None
    gps1_distance_nm: float | None = None
    ils_outer_marker: float | None = None
    ils_middle_marker: float | None = None
    ils_inner_marker: float | None = None
    aircraft_systems: dict[str, Any] | None = None


@dataclass
class TrendMetrics:
    duration_s: float
    delta_altitude_ft: float | None
    delta_airspeed_kts: float | None
    delta_ground_speed_kts: float | None
    delta_vsi_fpm: float | None
    avg_airspeed_kts: float | None
    avg_vertical_speed_fpm: float | None
    avg_roll_abs_deg: float
    avg_pitch_deg: float
    avg_throttle_used_ratio: float | None


@dataclass
class SituationReport:
    phase: str
    confidence: float
    evidence: list[str]
    risks: list[str]
    latest: FlightSnapshot
    trend_10s: TrendMetrics | None
    trend_30s: TrendMetrics | None

    def to_prompt_dict(self) -> dict[str, Any]:
        # 转成可直接注入提示词的结构，避免上层重复拼装
        return {
            "phase": self.phase,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "risks": self.risks,
            "latest": compact_snapshot(self.latest),
            "navigation": build_navigation_context(self.latest),
            "trend_10s": None if self.trend_10s is None else asdict(self.trend_10s),
            "trend_30s": None if self.trend_30s is None else asdict(self.trend_30s),
        }


@dataclass
class Action:
    type: ActionType
    value: float | int | None
    reason: str


@dataclass
class ActionPlan:
    # 一次动作计划可包含多个动作，便于做原子化校验和执行
    requested_by: str
    mode: ControlMode
    actions: list[Action] = field(default_factory=list)


@dataclass
class GuardResult:
    allowed: bool
    violations: list[str]


@dataclass
class ExecResult:
    success: bool
    executed: list[str]
    error: str | None = None
    timestamp_s: float = field(default_factory=time.time)
