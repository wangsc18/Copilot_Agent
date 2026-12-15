"""StateSummarizer —— 滑动窗口状态 → 趋势摘要 + 突变高亮（规则式）。

复用 copilot_situation.compute_trend_metrics()。规则式：精确、零延迟、可解释、可调阈值。
对窗口内的"数据突变"（疑似特情/风切变/异常）逐样本检测，单独高亮给模型。

输出 StateSummary.token，形如：
  [TREND 10s alt↑150ft(+901fpm) ias↓4kt gs→2kt hdgΔ+3° pit+2.1 rol3.0 thr0.41]
  [JUMP ias -9@8.0s alt -210@8.0s]  疑似特情/异常
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

from .copilot_core import FlightSnapshot, TrendMetrics
from .copilot_situation import compute_trend_metrics
from .navigation_context import build_navigation_context, build_navigation_trend

# 相邻观测值的 Δ 超过这些阈值即判为"突变"。
JUMP_THRESHOLDS: dict[str, float] = {
    "airspeed_kts": 8.0,
    "altitude_ft": 200.0,
    "vertical_speed_fpm": 600.0,
    "pitch_deg": 6.0,
    "roll_deg": 12.0,
    "heading_true_deg": 15.0,
    "throttle_used_ratio": 0.30,
}

_SHORT = {
    "airspeed_kts": "ias",
    "altitude_ft": "alt",
    "vertical_speed_fpm": "vsi",
    "pitch_deg": "pit",
    "roll_deg": "rol",
    "heading_true_deg": "hdg",
    "throttle_used_ratio": "thr",
}


@dataclass
class Jump:
    signal: str
    delta: float
    at_s: float


@dataclass
class StateSummary:
    window_s: float
    n_samples: int
    latest: FlightSnapshot | None
    trend: TrendMetrics | None
    jumps: list[Jump]
    token: str
    navigation_trend: dict[str, Any] | None = None
    field_sources: dict[str, str] = field(default_factory=dict)
    window_metrics: dict[str, float | None] = field(default_factory=dict)

    def to_prompt_dict(self) -> dict[str, Any]:
        current = None
        if self.latest is not None:

            def present(values: dict[str, Any]) -> dict[str, Any]:
                return {
                    key: value for key, value in values.items() if value is not None
                }

            def as_bool(value: float | None) -> bool | None:
                return None if value is None else bool(value)

            current = {
                "timestamp_s": self.latest.timestamp_s,
                "altitude_ft": self.latest.altitude_ft,
                "airspeed_kts": self.latest.airspeed_kts,
                "ground_speed_kts": self.latest.ground_speed_kts,
                "vertical_speed_fpm": self.latest.vertical_speed_fpm,
                "pitch_deg": self.latest.pitch_deg,
                "roll_deg": self.latest.roll_deg,
                "heading_true_deg": self.latest.heading_true_deg,
                "throttle_cmd": self.latest.throttle_cmd,
                "throttle_used_ratio": self.latest.throttle_used_ratio,
                "flaps_ratio": self.latest.flaps_ratio,
                "speedbrake_ratio": self.latest.speedbrake_ratio,
                "gear_ratio": self.latest.gear_ratio,
                "park_brake_ratio": self.latest.park_brake_ratio,
                "on_ground_any": self.latest.on_ground_any,
                "latitude_deg": self.latest.latitude_deg,
                "longitude_deg": self.latest.longitude_deg,
                "flight_dynamics": present(
                    {
                        "heading_magnetic_deg": self.latest.heading_magnetic_deg,
                        "roll_rate_deg_s": self.latest.roll_rate_deg_s,
                        "pitch_rate_deg_s": self.latest.pitch_rate_deg_s,
                        "yaw_rate_deg_s": self.latest.yaw_rate_deg_s,
                        "angle_of_attack_deg": self.latest.angle_of_attack_deg,
                        "sideslip_deg": self.latest.sideslip_deg,
                        "flight_path_pitch_deg": self.latest.flight_path_pitch_deg,
                        "flight_path_heading_deg": self.latest.flight_path_heading_deg,
                        "true_airspeed_m_s": self.latest.true_airspeed_m_s,
                        "normal_load_g": self.latest.normal_load_g,
                        "axial_load_g": self.latest.axial_load_g,
                        "side_load_g": self.latest.side_load_g,
                    }
                ),
                "control_state": present(
                    {
                        "pitch_control_ratio": self.latest.pitch_control_ratio,
                        "roll_control_ratio": self.latest.roll_control_ratio,
                        "yaw_control_ratio": self.latest.yaw_control_ratio,
                        "actual_elevator_deg": self.latest.actual_elevator_deg,
                        "actual_left_aileron_deg": self.latest.actual_left_aileron_deg,
                        "actual_right_aileron_deg": self.latest.actual_right_aileron_deg,
                        "actual_rudder_deg": self.latest.actual_rudder_deg,
                        "actual_flap_ratio": self.latest.actual_flap_ratio,
                        "actual_speedbrake_ratio": self.latest.actual_speedbrake_ratio,
                        "elevator_trim_ratio": self.latest.elevator_trim_ratio,
                        "aileron_trim_ratio": self.latest.aileron_trim_ratio,
                        "rudder_trim_ratio": self.latest.rudder_trim_ratio,
                    }
                ),
                "simulation": present(
                    {
                        "running_time_s": self.latest.sim_running_time_s,
                        "flight_time_s": self.latest.flight_time_s,
                        "paused": as_bool(self.latest.sim_paused),
                        "in_replay": as_bool(self.latest.sim_in_replay),
                        "speed_actual": self.latest.sim_speed_actual,
                    }
                ),
                "navigation": build_navigation_context(self.latest),
            }
        return {
            "window_s": self.window_s,
            "n_samples": self.n_samples,
            "current": current,
            "jumps": [
                {"signal": j.signal, "delta": j.delta, "at_s": j.at_s}
                for j in self.jumps
            ],
            "navigation_trend": self.navigation_trend,
            "field_sources": self.field_sources,
            "trend": None if self.trend is None else asdict(self.trend),
            "window_metrics": self.window_metrics,
            "token": self.token,
        }


def heading_delta(first: float, last: float) -> float:
    return (last - first + 180.0) % 360.0 - 180.0


def _detect_jumps(samples: list[FlightSnapshot]) -> list[Jump]:
    if len(samples) < 2:
        return []
    jumps: list[Jump] = []
    t0 = samples[0].timestamp_s
    for i in range(1, len(samples)):
        prev, cur = samples[i - 1], samples[i]
        at = cur.timestamp_s - t0
        for sig, thr in JUMP_THRESHOLDS.items():
            before, after = getattr(prev, sig), getattr(cur, sig)
            if before is None or after is None:
                continue
            if not math.isfinite(before) or not math.isfinite(after):
                continue
            dv = heading_delta(before, after) if sig == "heading_true_deg" else after - before
            if abs(dv) > thr:
                jumps.append(Jump(sig, dv, at))
    # 取幅度最大的若干条，再按时间排序展示
    jumps = sorted(jumps, key=lambda j: abs(j.delta), reverse=True)[:6]
    jumps.sort(key=lambda j: j.at_s)
    return jumps


def _arrow(d: float) -> str:
    return "↑" if d > 1e-6 else ("↓" if d < -1e-6 else "→")


def _fmt_trend_token(
    samples: list[FlightSnapshot], trend: TrendMetrics, window_s: float,
    sources: dict[str, str], metrics: dict[str, float | None],
) -> str:
    parts = [f"TREND {window_s:.0f}s"]

    def change(label: str, value: float | None, unit: str) -> str:
        return f"{label}=NA" if value is None else f"{label}{_arrow(value)}{abs(value):.0f}{unit}"

    altitude_label = "alt_geom" if "geometric" in sources.get("altitude_ft", "") else "alt"
    parts.append(change(altitude_label, trend.delta_altitude_ft, "ft"))
    vsi = trend.avg_vertical_speed_fpm
    vsi_label = "vsi_est" if "derived" in sources.get("vertical_speed_fpm", "") else "vsi"
    parts.append(f"{vsi_label}=NA" if vsi is None else f"{vsi_label}{vsi:+.0f}fpm")
    parts.append(change("ias", trend.delta_airspeed_kts, "kt"))
    gs_label = "gs_est" if "derived" in sources.get("ground_speed_kts", "") else "gs"
    parts.append(change(gs_label, trend.delta_ground_speed_kts, "kt"))
    hdg_delta = metrics["delta_heading_deg"]
    parts.append(f"hdgΔ{hdg_delta:+.0f}°")
    parts.append(f"pit{trend.avg_pitch_deg:+.1f} rol{trend.avg_roll_abs_deg:.1f}")
    thr = trend.avg_throttle_used_ratio
    parts.append("thr=NA" if thr is None else f"thr{thr:.2f}")
    if sources:
        parts.append(f"bank_range[{metrics['roll_min_deg']:+.1f},{metrics['roll_max_deg']:+.1f}]")
        span = metrics["altitude_range_ft"]
        if span is not None:
            parts.append(f"alt_span{span:.0f}ft")
    return "[" + " ".join(parts) + "]"


def _fmt_jump_token(jumps: list[Jump]) -> str:
    if not jumps:
        return ""
    seg = " ".join(
        f"{_SHORT.get(j.signal, j.signal)} {j.delta:+.0f}@{j.at_s:.1f}s" for j in jumps
    )
    return f"[JUMP {seg}]  观测突变（非故障诊断）"


def summarize(
    samples: list[FlightSnapshot], window_s: float | None = None,
    *, field_sources: dict[str, str] | None = None,
) -> StateSummary:
    """规则式：趋势 + 突变 → StateSummary。"""
    if not samples:
        return StateSummary(0.0, 0, None, None, [], "[TREND no-data]")
    latest = samples[-1]
    sources = dict(field_sources or {})
    if len(samples) < 2:
        alt = "NA" if latest.altitude_ft is None else f"{latest.altitude_ft:.0f}ft"
        ias = "NA" if latest.airspeed_kts is None else f"{latest.airspeed_kts:.0f}kt"
        alt_label = "alt_geom" if "geometric" in sources.get("altitude_ft", "") else "alt"
        return StateSummary(
            0.0,
            len(samples),
            latest,
            None,
            [],
            f"[STATE t={latest.timestamp_s:.1f} {alt_label}={alt} ias={ias} "
            f"hdg{latest.heading_true_deg:.0f}° pit{latest.pitch_deg:+.1f}]",
            field_sources=sources,
        )
    trend = compute_trend_metrics(samples)
    jumps = _detect_jumps(samples)
    ws = (
        window_s
        if window_s is not None
        else (samples[-1].timestamp_s - samples[0].timestamp_s)
    )
    altitudes = [s.altitude_ft for s in samples]
    metrics = {
        "delta_heading_deg": sum(
            heading_delta(a.heading_true_deg, b.heading_true_deg)
            for a, b in zip(samples, samples[1:])
        ),
        "altitude_range_ft": (
            max(altitudes) - min(altitudes)
            if all(v is not None and math.isfinite(v) for v in altitudes) else None
        ),
        "pitch_min_deg": min(s.pitch_deg for s in samples),
        "pitch_max_deg": max(s.pitch_deg for s in samples),
        "roll_min_deg": min(s.roll_deg for s in samples),
        "roll_max_deg": max(s.roll_deg for s in samples),
    }
    token = _fmt_trend_token(samples, trend, ws, sources, metrics)
    jt = _fmt_jump_token(jumps)
    if jt:
        token = token + "\n" + jt
    return StateSummary(
        float(ws),
        len(samples),
        latest,
        trend,
        jumps,
        token,
        navigation_trend=build_navigation_trend(samples[0], latest),
        field_sources=sources,
        window_metrics=metrics,
    )
