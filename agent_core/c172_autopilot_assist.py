"""C172 execution skills missing from its native AP: departure, power, altitude selection."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

from .copilot_core import Action, ActionPlan, ActionType, ControlMode


def clamp(value, low, high):
    return max(low, min(high, value))


@dataclass(frozen=True)
class C172AssistTuning:
    rotate_kts: float = 55
    climb_kts: float = 75
    handoff_agl_ft: float = 100
    default_climb_ft: float = 1000
    rotation_pitch_deg: float = 7
    pitch_rate_deg_s: float = 2
    pitch_kp: float = 0.045
    pitch_ki: float = 0.008
    pitch_kd: float = 0.025
    roll_kp: float = 0.055
    roll_ki: float = 0.005
    roll_kd: float = 0.025
    heading_kp: float = 0.035
    heading_ki: float = 0.004
    heading_kd: float = 0.04
    axis_limit: float = 0.4
    axis_slew_per_s: float = 0.5
    throttle_slew_per_s: float = 0.3
    altitude_kp_fpm_per_ft: float = 3
    vs_slew_fpm_per_s: float = 200
    vs_quantum_fpm: float = 25
    capture_band_ft: float = 15
    capture_vs_fpm: float = 100
    recapture_band_ft: float = 50
    cruise_throttle: float = 0.55
    power_vs_gain: float = 0.0005
    speed_kp: float = 0.025
    speed_ki: float = 0.005
    climb_speed_margin_kts: float = 10
    climb_limit_fpm_per_kt: float = 100
    # X-Plane C172 Pilot Operating Manual, Vg. Sink/gains are experimental executor tuning.
    glide_kts: float = 68
    glide_sink_fpm: float = 700
    glide_min_sink_fpm: float = 150
    glide_max_sink_fpm: float = 2000
    glide_speed_kp: float = 70
    glide_speed_ki: float = 8
    glide_speed_kd: float = 180
    glide_integral_limit_fpm: float = 600
    glide_vs_slew_fpm_per_s: float = 800

    @classmethod
    def from_env(cls):
        values = {name: float(os.getenv(env, str(getattr(cls, name)))) for name, env in (
            ("rotate_kts", "JEV_C172_ROTATE_KTS"), ("climb_kts", "JEV_C172_CLIMB_KTS"),
            ("handoff_agl_ft", "JEV_C172_HANDOFF_AGL_FT"), ("glide_kts", "JEV_C172_GLIDE_KTS"))}
        if any(not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError("C172 departure parameters must be finite positive numbers")
        if values["climb_kts"] <= values["rotate_kts"]:
            raise ValueError("C172 climb speed must exceed rotation speed")
        if not 55 <= values["glide_kts"] <= 90:
            raise ValueError("C172 glide speed must be within the skill range [55,90]")
        return cls(**values)


class C172AutopilotAssist:
    def __init__(self, tuning=None):
        self.tuning = tuning or C172AssistTuning.from_env()
        self.reset()

    def reset(self):
        self.phase = "idle"
        self.ground_altitude = None
        self.runway_heading = None
        self.pitch_target = 0.0
        self.integrals = {}
        self.axes = {}
        self.throttle = None
        self.vs = None
        self.hold_target = None
        self.feedback = {}
        self.reset_glide()

    def reset_glide(self):
        self._glide_vs = None
        self._glide_integral = 0.0
        self._glide_previous_speed = None
        self._glide_speed_rate = 0.0

    @property
    def departing(self):
        return self.phase in {"takeoff_roll", "rotation", "initial_climb"}

    def begin_departure(self, snapshot):
        self.reset()
        self.phase = "takeoff_roll"
        self.ground_altitude = snapshot.altitude_ft
        self.runway_heading = snapshot.heading_magnetic_deg
        self.pitch_target = snapshot.pitch_deg
        self.throttle = clamp(snapshot.throttle_cmd, 0, 1)

    def _axis(self, name, error, rate, kp, ki, kd, dt):
        t = self.tuning
        integral = self.integrals.get(name, 0)
        raw = kp * error + integral - kd * rate
        if abs(raw) < t.axis_limit or raw * error < 0:
            integral = clamp(integral + ki * error * dt, -t.axis_limit / 2, t.axis_limit / 2)
        self.integrals[name] = integral
        wanted = clamp(kp * error + integral - kd * rate, -t.axis_limit, t.axis_limit)
        previous = self.axes.get(name, 0)
        self.axes[name] = previous + clamp(wanted - previous, -t.axis_slew_per_s * dt, t.axis_slew_per_s * dt)
        return self.axes[name]

    def departure(self, snapshot, dt, *, stage=None, heading_deg=None, pitch_deg=None, throttle=None):
        t = self.tuning
        grounded = bool(snapshot.on_ground_any)
        agl = snapshot.radio_altitude_ft
        if agl is None:
            agl = snapshot.altitude_ft - self.ground_altitude
        if stage is None and not grounded and agl >= t.handoff_agl_ft and snapshot.vertical_speed_fpm > 0:
            self.phase = "autopilot"
            return None
        if stage is not None:
            self.phase = stage
        elif not grounded:
            self.phase = "initial_climb"
        elif self.phase == "takeoff_roll" and snapshot.airspeed_kts >= t.rotate_kts:
            self.phase = "rotation"
        desired_pitch = t.rotation_pitch_deg if pitch_deg is None else pitch_deg
        if self.phase == "initial_climb":
            desired_pitch = clamp(t.rotation_pitch_deg + 0.25 * (snapshot.airspeed_kts - t.climb_kts), 2, 9)
        if self.phase == "takeoff_roll":
            self.pitch_target = snapshot.pitch_deg
        else:
            self.pitch_target += clamp(desired_pitch - self.pitch_target, -t.pitch_rate_deg_s * dt, t.pitch_rate_deg_s * dt)
        pitch = 0.0 if self.phase == "takeoff_roll" else self._axis(
            "pitch", self.pitch_target - snapshot.pitch_deg, snapshot.pitch_rate_deg_s or 0,
            t.pitch_kp, t.pitch_ki, t.pitch_kd, dt)
        roll = self._axis("roll", -snapshot.roll_deg, snapshot.roll_rate_deg_s or 0,
                          t.roll_kp, t.roll_ki, t.roll_kd, dt)
        if heading_deg is not None:
            self.runway_heading = heading_deg
        heading_error = (self.runway_heading - snapshot.heading_magnetic_deg + 180) % 360 - 180
        rudder = self._axis("rudder", heading_error, snapshot.yaw_rate_deg_s or 0,
                            t.heading_kp, t.heading_ki, t.heading_kd, dt)
        wanted_throttle = 1.0 if throttle is None else throttle
        self.throttle += clamp(wanted_throttle - self.throttle, -t.throttle_slew_per_s * dt, t.throttle_slew_per_s * dt)
        self.feedback = {"phase": self.phase, "runway_heading": self.runway_heading,
                         "rotate_kts": t.rotate_kts, "pitch_target_deg": self.pitch_target,
                         "controls": {"pitch": pitch, "roll": roll, "rudder": rudder, "throttle": self.throttle}}
        plan = self._plan(pitch, roll, rudder, self.throttle, hold=False)
        if stage is not None:
            # Atomic configuration owns brakes; attitude feedback must not overwrite them.
            plan.actions[:] = plan.actions[:4]
        return plan

    @staticmethod
    def _plan(pitch, roll, rudder, throttle, *, hold):
        actions = [Action(kind, value, "c172_feedback") for kind, value in (
            (ActionType.SET_PITCH_CMD, pitch), (ActionType.SET_ROLL_CMD, roll),
            (ActionType.SET_RUDDER_CMD, rudder), (ActionType.SET_THROTTLE, throttle))]
        actions.append(Action(ActionType.SET_PARK_BRAKE, 1, "runway_hold") if hold else
                       Action(ActionType.RELEASE_BRAKES, 0, "takeoff"))
        return ActionPlan("c172_autopilot_assist", ControlMode.SUPERVISED_AUTO, actions)

    def hold_on_runway(self):
        self.reset()
        self.phase = "runway_hold"
        self.feedback = {"phase": self.phase}
        return self._plan(0, 0, 0, 0, hold=True)

    def airborne(self, command, snapshot, feedback, dt):
        effective = self.altitude(command, snapshot, dt)
        throttle = self.power(command["targets"]["airspeed_kts"], snapshot, dt, self._wanted_vs)
        self.feedback["throttle"] = throttle
        return effective, throttle

    def altitude(self, command, snapshot, dt):
        t = self.tuning
        targets = dict(command["targets"])
        altitude = targets["altitude_ft"]
        error = altitude - snapshot.altitude_ft
        speed_error = targets.get("airspeed_kts", snapshot.airspeed_kts) - snapshot.airspeed_kts
        max_vs = command.get("max_vertical_speed_fpm", 500)
        if self.hold_target != altitude:
            self.hold_target = None
        if abs(error) <= t.capture_band_ft and abs(snapshot.vertical_speed_fpm) <= t.capture_vs_fpm:
            self.hold_target = altitude
        if abs(error) > t.recapture_band_ft:
            self.hold_target = None
        if self.hold_target is not None:
            vertical, wanted_vs = "altitude_hold", 0.0
            self.phase = "altitude_hold"
        else:
            vertical = "vs"
            wanted_vs = clamp(t.altitude_kp_fpm_per_ft * error, -max_vs, max_vs)
            if wanted_vs > 0 and "airspeed_kts" in targets:
                available = max(0, t.climb_speed_margin_kts - speed_error) * t.climb_limit_fpm_per_kt
                wanted_vs = min(wanted_vs, available)
            self.phase = "altitude_tracking"
        if self.vs is None:
            self.vs = snapshot.vertical_speed_fpm
        self.vs += clamp(wanted_vs - self.vs, -t.vs_slew_fpm_per_s * dt, t.vs_slew_fpm_per_s * dt)
        targets["vertical_speed_fpm"] = round(self.vs / t.vs_quantum_fpm) * t.vs_quantum_fpm
        effective = {"lateral": command["lateral"], "vertical": vertical, "targets": targets,
                     "autothrottle": False, "configuration": command.get("configuration", {})}
        self._wanted_vs = wanted_vs
        self.feedback = {"phase": self.phase, "target_altitude_ft": altitude, "altitude_error_ft": error,
                         "target_airspeed_kts": targets.get("airspeed_kts"), "speed_error_kts": speed_error,
                         "commanded_vs_fpm": targets["vertical_speed_fpm"]}
        return effective

    def glide(self, command, airspeed_kts, snapshot, dt):
        """Outer IAS loop changes native AP VS; X-Plane still controls elevator/trim."""
        t = self.tuning
        error = snapshot.airspeed_kts - airspeed_kts
        if self._glide_previous_speed is not None:
            rate = (snapshot.airspeed_kts - self._glide_previous_speed) / dt
            self._glide_speed_rate += min(1.0, dt) * (rate - self._glide_speed_rate)
        self._glide_previous_speed = snapshot.airspeed_kts
        raw = -t.glide_sink_fpm + t.glide_speed_kp * error + self._glide_integral + t.glide_speed_kd * self._glide_speed_rate
        lo, hi = -t.glide_max_sink_fpm, -t.glide_min_sink_fpm
        if lo < raw < hi or raw <= lo and error > 0 or raw >= hi and error < 0:
            self._glide_integral = clamp(self._glide_integral + t.glide_speed_ki * error * dt,
                                         -t.glide_integral_limit_fpm, t.glide_integral_limit_fpm)
        wanted = clamp(raw, lo, hi)
        if self._glide_vs is None:
            # Never inherit the old positive climb setpoint after a loss-of-power intervention.
            self._glide_vs = wanted
        else:
            self._glide_vs += clamp(wanted - self._glide_vs,
                                    -t.glide_vs_slew_fpm_per_s * dt, t.glide_vs_slew_fpm_per_s * dt)
        self.hold_target, self.vs = None, None
        self.phase = "glide_airspeed"
        targets = {k: v for k, v in command["targets"].items() if k not in {"altitude_ft", "airspeed_kts"}}
        targets["vertical_speed_fpm"] = round(self._glide_vs / t.vs_quantum_fpm) * t.vs_quantum_fpm
        self.feedback = {"phase": self.phase, "target_airspeed_kts": airspeed_kts,
                         "actual_airspeed_kts": snapshot.airspeed_kts, "speed_rate_kts_s": self._glide_speed_rate,
                         "commanded_vs_fpm": targets["vertical_speed_fpm"], "altitude_capture": False}
        return {**command, "vertical": "vs", "targets": targets, "autothrottle": False, "capture_altitude": False}

    def power(self, airspeed_kts, snapshot, dt, wanted_vs=0):
        t = self.tuning
        speed_error = airspeed_kts - snapshot.airspeed_kts
        if self.throttle is None:
            self.throttle = clamp(snapshot.throttle_cmd, 0, 1)
        integral = self.integrals.get("power", 0)
        feedforward = t.cruise_throttle + t.power_vs_gain * wanted_vs
        power = feedforward + t.speed_kp * speed_error + integral
        if 0 < power < 1 or (power >= 1 and speed_error < 0) or (power <= 0 and speed_error > 0):
            integral = clamp(integral + t.speed_ki * speed_error * dt, -0.4, 0.4)
        self.integrals["power"] = integral
        power = clamp(feedforward + t.speed_kp * speed_error + integral, 0, 1)
        self.throttle += clamp(power - self.throttle, -t.throttle_slew_per_s * dt, t.throttle_slew_per_s * dt)
        self.feedback.update(target_airspeed_kts=airspeed_kts, speed_error_kts=speed_error, throttle=self.throttle)
        return self.throttle
