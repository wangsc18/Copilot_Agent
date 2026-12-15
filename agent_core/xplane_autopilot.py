"""XPC adapter for X-Plane's built-in autopilot, not AI Flies Your Aircraft."""
from __future__ import annotations

import math
import os
import struct
import threading
import time

import xpc


AP = "sim/cockpit2/autopilot/"
READS = {
    "ap_type": "sim/aircraft/autopilot/preconfigured_ap_type",
    "single_axis": "sim/aircraft/autopilot/single_axis_autopilot",
    "mode_bits": "sim/cockpit/autopilot/autopilot_state",
    "flight_director_mode": AP + "flight_director_mode",
    "servos_on": AP + "servos_on",
    "autothrottle_on": AP + "autothrottle_on",
    "autothrottle_mode": AP + "autothrottle_enabled",
    "altitude_ft": AP + "altitude_dial_ft",
    "held_altitude_ft": AP + "altitude_hold_ft",
    "airspeed_kts": AP + "airspeed_dial_kts",
    "heading_magnetic_deg": AP + "heading_dial_deg_mag_pilot",
    "vertical_speed_fpm": AP + "vvi_dial_fpm",
    "pitch_deg": AP + "sync_hold_pitch_deg",
    "roll_deg": AP + "sync_hold_roll_deg",
    "altitude_status": AP + "altitude_hold_status",
    "pitch_servo": "sim/joystick/servo_pitch_ratio",
    "roll_servo": "sim/joystick/servo_roll_ratio",
}
SETPOINTS = {key: READS[key] for key in (
    "altitude_ft", "airspeed_kts", "heading_magnetic_deg", "vertical_speed_fpm", "pitch_deg", "roll_deg")}
CONFIGURATION = {
    "set_flaps": ("sim/flightmodel/controls/flaprqst", 100.0),
    "set_speedbrake": ("sim/flightmodel/controls/sbrkrqst", 100.0),
    "set_gear": ("sim/cockpit/switches/gear_handle_status", 1.0),
    "parkbrake": ("sim/flightmodel/controls/parkbrake", 1.0),
}
LATERAL = {"heading": (2, "heading"), "roll": (4, "wing_leveler"), "nav": (256 | 512, "NAV")}
VERTICAL = {"flch": (8 | 64, "level_change"), "vs": (16, "vertical_speed"), "pitch": (128, "pitch_sync"),
            "altitude_hold": (16384, "altitude_hold")}
ALT_HOLD = 16384
ALT_ARM = 32
AP_RETRY_INTERVAL_S = 1.0
AP_DATAREF_RETRY_AFTER_S = 2.0
MODE_WRITES = {name: mask for mask, name in (*LATERAL.values(), *VERTICAL.values())}
MODE_WRITES.update(NAV=256, level_change=64, altitude_arm=ALT_ARM,
                   autothrottle_on=1, autothrottle_off=1)


class AutopilotReadbackError(RuntimeError):
    """A failed observation is not a request to disconnect the autopilot."""


class XPlaneAutopilot:
    def __init__(self, *, xp_host="127.0.0.1", xp_port=49009, timeout_ms=1000, client=None):
        self._connection = dict(xpHost=xp_host, xpPort=xp_port, timeout=timeout_ms)
        self._client = client
        self._owns_connection = client is None
        self._lock = threading.RLock()
        self._last_command = None
        self._owned = False
        self._manual_owned = False
        self._owns_throttle = False
        self._last_mode_attempt = -math.inf
        self._unconfirmed_since = None
        self.throttle_setting = os.getenv("JEV_AP_AUTOTHROTTLE", "auto").lower()
        if self.throttle_setting not in {"auto", "on", "off"}:
            raise ValueError("JEV_AP_AUTOTHROTTLE must be auto, on or off")

    def _connect(self):
        if self._client is None:
            self._client = xpc.XPlaneConnect(**self._connection)
        return self._client

    def _read_datarefs(self, refs):
        try:
            rows = self._connect().getDREFs(refs)
            if len(rows) != len(refs):
                raise AutopilotReadbackError(
                    f"Incomplete autopilot readback: expected {len(refs)} rows, received {len(rows)}")
            for ref, row in zip(refs, rows):
                if len(row) != 1 or not math.isfinite(row[0]) or row[0] == -998:
                    raise AutopilotReadbackError(f"Invalid autopilot scalar readback: {ref}")
            return rows
        except (OSError, struct.error, AutopilotReadbackError) as exc:
            # GETD replies have no request ID. A fresh socket discards late replies.
            if self._owns_connection:
                self.close()
            raise AutopilotReadbackError(str(exc)) from exc

    def read(self):
        with self._lock:
            rows = self._read_datarefs(list(READS.values()))
            values = {key: float(row[0]) for key, row in zip(READS, rows)}
            values["mode_bits"] = int(values["mode_bits"])
            values["capabilities"] = self.capabilities(values)
            return values

    def capabilities(self, feedback):
        ap_type = int(feedback["ap_type"])
        dual = not bool(feedback["single_axis"])
        throttle = self.throttle_setting == "on" or (self.throttle_setting == "auto" and ap_type == 1)
        return {"ap_type": ap_type, "dual_axis": dual, "autothrottle": throttle,
                "speed_by_pitch": dual and ap_type in (0, 1, 2, 9),
                "attitude_hold": ap_type in (0, 1, 2),
                "altitude_capture": dual and ap_type in (0, 1, 2, 4, 7, 9),
                "altitude_hold": dual and ap_type in (0, 1, 2, 3, 4, 6, 7, 8, 9),
                "scope": "Built-in airborne autopilot; no taxi, takeoff roll, rotation or automatic configuration."}

    def apply(self, command, *, defer_handoff=False):
        with self._lock:
            client = self._connect()
            feedback = self.read()
            previous = self._last_command or {}
            missing = self.confirmation_errors(command, feedback)
            if command == previous and not missing:
                self._unconfirmed_since = None
                return {"ok": True, "sent": False, "feedback": feedback,
                        "confirmed": True, "confirmation_errors": []}
            now = time.monotonic()
            if self._unconfirmed_since is None:
                self._unconfirmed_since = now
            mode_change = any(previous.get(k) != command[k] for k in ("lateral", "vertical"))
            retry_due = mode_change or now - self._last_mode_attempt >= AP_RETRY_INTERVAL_S
            if command == previous and not retry_due:
                return {"ok": True, "sent": False, "confirmed": False,
                        "feedback": feedback, "confirmation_errors": missing}
            lateral, vertical = command["lateral"], command["vertical"]
            targets = command["targets"]
            if lateral not in LATERAL or vertical not in VERTICAL:
                raise ValueError("Unsupported autopilot mode")
            if not feedback["capabilities"]["dual_axis"]:
                raise ValueError("This backend requires a dual-axis autopilot")
            if not all(key in SETPOINTS and math.isfinite(value) for key, value in targets.items()):
                raise ValueError("Invalid autopilot setpoint")
            if not self._owned:
                # XPC CTRL throttle writes latch this override; it must not fight the autothrottle.
                release = {
                    "sim/operation/override/override_autopilot": 0,
                }
                client.sendDREFs(list(release), list(release.values()))
                if not (defer_handoff and self._manual_owned):
                    self._release_manual_inputs()
                self._owned = True
            writes = {SETPOINTS[key]: value for key, value in targets.items()}
            client.sendDREFs(list(writes), list(writes.values()))
            bits = feedback["mode_bits"]
            same_altitude = previous.get("targets", {}).get("altitude_ft") == targets.get("altitude_ft")
            captured = ("altitude_ft" in targets and bool(bits & ALT_HOLD) and same_altitude
                        and previous.get("vertical") == vertical)
            commands = []
            if command["autothrottle"] and (not previous.get("autothrottle") or
                    not feedback["autothrottle_on"] or
                    (not captured and previous.get("vertical") != vertical)):
                commands.append("autothrottle_on")
            elif not command["autothrottle"] and self._owns_throttle:
                commands.append("autothrottle_off")
            mask, name = LATERAL[lateral]
            if not bits & mask:
                commands.append(name)
            mask, name = VERTICAL[vertical]
            if not (captured and vertical in ("flch", "vs")):
                if (feedback["capabilities"]["altitude_capture"] and vertical in ("flch", "vs")
                        and "altitude_ft" in targets and not bits & ALT_ARM and not captured):
                    commands.append("altitude_arm")
                if not bits & mask or (vertical != "altitude_hold" and
                        (previous.get("vertical") != vertical or not same_altitude)):
                    commands.append(name)
            transport = "setpoints_only"
            sent_commands = []
            if retry_due:
                self._last_mode_attempt = now
                use_datarefs = now - self._unconfirmed_since >= AP_DATAREF_RETRY_AFTER_S
                transport = "dataref_retry" if use_datarefs else "command"
                if feedback["flight_director_mode"] == 0:
                    client.sendDREF(AP + "flight_director_mode", 1)
                for name in commands:
                    if use_datarefs:
                        # Read before each single-bit toggle; never write a combined mode mask.
                        current = int(self._read_datarefs([READS["mode_bits"]])[0][0])
                        mask = MODE_WRITES[name]
                        enabled = bool(current & mask)
                        if enabled == (name == "autothrottle_off"):
                            client.sendDREF(READS["mode_bits"], mask)
                            sent_commands.append(name)
                    else:
                        client.sendCOMM("sim/autopilot/" + name)
                        sent_commands.append(name)
                client.sendDREFs(list(writes), list(writes.values()))
                if "autothrottle_on" in sent_commands:
                    self._owns_throttle = True
                elif "autothrottle_off" in sent_commands:
                    self._owns_throttle = False
                mode_feedback = self.read()
                modes_ready = not [e for e in self.confirmation_errors(command, mode_feedback)
                                   if e != "servos_off"]
                if not mode_feedback["servos_on"] and (not defer_handoff or modes_ready):
                    if use_datarefs:
                        client.sendDREF(AP + "flight_director_mode", 2)
                    else:
                        client.sendCOMM("sim/autopilot/servos_on")
                    sent_commands.append("servos_on")
            # Mode buttons synchronize IAS/VVI/pitch to the current state. Restore requested setpoints AFTER them.
            client.sendDREFs(list(writes), list(writes.values()))
            if command.get("capture_altitude") is False:
                # autopilot_state writes toggle ONE bit, not an entire mode bitmask.
                # https://developer.x-plane.com/article/accessing-the-x-plane-autopilot-from-datarefs/
                current_bits = int(self._read_datarefs([READS["mode_bits"]])[0][0])
                if current_bits & ALT_ARM:
                    client.sendDREF(READS["mode_bits"], ALT_ARM)
            for key, value in command.get("configuration", {}).items():
                ref, divisor = CONFIGURATION[key]
                client.sendDREF(ref, value / divisor)
            self._last_command = command
            return {"ok": True, "sent": True, "confirmed": False, "commands": sent_commands,
                    "setpoints": targets, "configuration": command.get("configuration", {}),
                    "write_path": "xpc_autopilot", "mode_transport": transport,
                    "confirmation_errors": missing, "feedback_before_write": feedback}

    @staticmethod
    def confirmation_errors(command, feedback):
        bits = feedback["mode_bits"]
        lateral = bool(bits & LATERAL[command["lateral"]][0])
        vertical = bool(bits & VERTICAL[command["vertical"]][0])
        if command["vertical"] in ("flch", "vs"):
            if "altitude_ft" in command["targets"]:
                vertical = vertical or bool(bits & ALT_HOLD)
            if feedback["capabilities"]["altitude_capture"] and "altitude_ft" in command["targets"]:
                vertical = vertical and bool(bits & (ALT_HOLD | ALT_ARM))
            if command.get("capture_altitude") is False:
                vertical = vertical and not bool(bits & ALT_ARM)
        target_fields = ["airspeed_kts"]
        if feedback["capabilities"]["altitude_capture"]:
            target_fields.append("altitude_ft")
        if command["lateral"] == "heading":
            target_fields.append("heading_magnetic_deg")
        if command["lateral"] == "roll":
            target_fields.append("roll_deg")
        if command["vertical"] == "pitch":
            target_fields.append("pitch_deg")
        if command["vertical"] == "vs" and not bits & ALT_HOLD:
            target_fields.append("vertical_speed_fpm")
        errors = []
        if not feedback["servos_on"]:
            errors.append("servos_off")
        if not lateral:
            errors.append("lateral_mode_not_active")
        if not vertical:
            errors.append("vertical_mode_not_active")
        errors.extend("setpoint_mismatch:" + key for key in target_fields
                      if key in command["targets"] and abs(feedback[key] - command["targets"][key]) > 1.0)
        if command["autothrottle"] and not feedback["autothrottle_on"]:
            errors.append("autothrottle_off")
        return errors

    @staticmethod
    def matches(command, feedback):
        return not XPlaneAutopilot.confirmation_errors(command, feedback)

    def _release_manual_inputs(self):
        client = self._connect()
        release = {"sim/flightmodel/engine/ENGN_thro_override": -2.0,
                   "sim/operation/override/override_joystick": 0}
        for axis in ("pitch", "roll", "heading"):
            release["sim/joystick/yoke_" + axis + "_ratio"] = 0
            release["sim/operation/override/override_joystick_" + axis] = 0
        client.sendDREFs(list(release), list(release.values()))
        self._manual_owned = False

    def complete_handoff(self, command, feedback):
        with self._lock:
            if not self.matches(command, feedback):
                return False
            self._release_manual_inputs()
            self._unconfirmed_since = None
            return True

    def release(self):
        with self._lock:
            if not self._owned and not self._manual_owned:
                return {"ok": True, "sent": False}
            client = self._connect()
            client.sendCOMM("sim/autopilot/servos_off_any")
            # Release must also work when this installation ignores COMM packets.
            client.sendDREF(AP + "flight_director_mode", 0)
            if self._owns_throttle:
                client.sendCOMM("sim/autopilot/autothrottle_off")
            if self._manual_owned:
                for axis in ("pitch", "roll", "heading"):
                    client.sendDREF("sim/joystick/yoke_" + axis + "_ratio", 0)
                    client.sendDREF("sim/operation/override/override_joystick_" + axis, 0)
                client.sendDREF("sim/flightmodel/engine/ENGN_thro_override", -2)
            self._manual_owned = False
            self._owned = self._owns_throttle = False
            self._last_command = None
            self._last_mode_attempt = -math.inf
            self._unconfirmed_since = None
            return {"ok": True, "sent": True, "write_path": "autopilot_handoff"}

    def begin_takeoff(self):
        with self._lock:
            self.release()
            client = self._connect()
            client.sendCOMM("sim/autopilot/servos_off_any")
            client.sendDREF(AP + "flight_director_mode", 0)
            for axis in ("pitch", "roll", "heading"):
                client.sendDREF("sim/operation/override/override_joystick_" + axis, 1)
            self._manual_owned = True

    def write_throttle(self, value):
        with self._lock:
            self._connect().sendDREF("sim/cockpit2/engine/actuators/throttle_ratio_all", value)

    def configure(self, changes):
        with self._lock:
            for key, value in changes.items():
                ref, divisor = CONFIGURATION[key]
                self._connect().sendDREF(ref, value / divisor)
            return {"ok": True, "configuration": changes, "write_path": "xpc_configuration"}

    def manual_power(self):
        with self._lock:
            if self.read()["autothrottle_on"]:
                self._connect().sendCOMM("sim/autopilot/autothrottle_off")
            self._owns_throttle = False

    def close(self):
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
