import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import xpc

from agent_core.agent_tools import AgentToolBridge
from agent_core.control_authority import ControlRuntimeMode
from agent_core.xplane_autopilot import ALT_ARM, ALT_HOLD, READS, XPlaneAutopilot
from code_test.fixtures import make_snapshot


GOAL = {
    "schema_version": 1, "objective": "Climb to 6000 feet and maintain",
    "targets": [
        {"field": "altitude_ft", "value": 6000, "tolerance": 50},
        {"field": "airspeed_kts", "value": 220, "tolerance": 5},
        {"field": "heading_magnetic_deg", "value": 85, "tolerance": 3}],
    "guidance": "Use heading and FLCH, then retain native altitude capture.",
    "review_after_s": 60, "stop_when_complete": False, "configuration_options": [],
}


class FakeXPC:
    def __init__(self):
        self.values = {ref: 0.0 for ref in READS.values()}
        self.values[READS["ap_type"]] = 1
        self.commands = []
        self.writes = []

    def getDREFs(self, refs):
        return [(self.values[ref],) for ref in refs]

    def sendDREFs(self, refs, values):
        for ref, value in zip(refs, values):
            self.sendDREF(ref, value)

    def sendDREF(self, ref, value):
        self.values[ref] = value
        self.writes.append((ref, value))

    def sendCOMM(self, command):
        self.commands.append(command)
        name = command.rsplit("/", 1)[1]
        bits = self.values[READS["mode_bits"]]
        if name == "servos_on":
            self.values[READS["servos_on"]] = 1
        elif name == "servos_off_any":
            self.values[READS["servos_on"]] = 0
        elif name in {"autothrottle_on", "autothrottle_off"}:
            self.values[READS["autothrottle_on"]] = int(name == "autothrottle_on")
        elif name == "heading":
            bits = (int(bits) & ~(4 | 256 | 512)) | 2
        elif name == "altitude_arm":
            bits = int(bits) | ALT_ARM
        elif name == "level_change":
            bits = (int(bits) & ~(16 | 128 | ALT_HOLD)) | 64
            # Native mode buttons can synchronize their dials to the current state.
            self.values[READS["airspeed_kts"]] = 195
        elif name == "vertical_speed":
            bits = (int(bits) & ~(64 | 8 | 128 | ALT_HOLD)) | 16
            self.values[READS["vertical_speed_fpm"]] = 0
        elif name == "altitude_hold":
            bits = (int(bits) & ~(64 | 8 | 128 | 16)) | ALT_HOLD
        self.values[READS["mode_bits"]] = bits

    def close(self):
        pass


class JevAutopilotSmokeTest(unittest.TestCase):
    def test_bridge_select_capture_retarget_cancel_and_shadow(self):
        packets = []
        command = "sim/autopilot/heading"
        xpc.XPlaneConnect.sendCOMM(SimpleNamespace(sendUDP=packets.append), command)
        self.assertEqual(packets, [b"COMM\x00" + bytes([len(command)]) + command.encode("ascii")])
        fake = FakeXPC()
        stages = []
        snapshot = make_snapshot(altitude_ft=3000, airspeed_kts=220, heading_magnetic_deg=85,
                                 on_ground_any=0, sim_paused=0, sim_in_replay=0)

        def answer(request):
            payload = json.loads(request.content)
            stage = next(iter(payload["questions"]))
            stages.append(stage)
            if stage == "tactic":
                return httpx.Response(200, json={"answers": {
                    "tactic": {"choice": "follow_guidance", "confidence": 0.95},
                    "review": {"choice": "continue", "confidence": 0.95}}})
            self.assertEqual(stage, "autopilot")
            candidate = json.loads(payload["questions"][stage]["criteria"]["heading_flch"])
            self.assertEqual(candidate["targets"]["heading_magnetic_deg"], 85)
            return httpx.Response(200, json={"answers": {stage: {
                "choice": "heading_flch", "confidence": 0.95}}})

        def forbidden_write(plan):
            self.fail("Autopilot backend must not write direct control vectors")

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "TYPESAFE_API_KEY": "test-key", "JEV_LOW_LEVEL": "autopilot",
            "JEV_AP_AUTOTHROTTLE": "auto", "JEV_TRACE_DIR": directory,
            "COPILOT_PLANNING_AIRCRAFT": "B738",
        }), redirect_stdout(io.StringIO()):
            adapter = XPlaneAutopilot(client=fake)
            with patch("agent_core.xplane_autopilot.XPlaneAutopilot", return_value=adapter):
                bridge = AgentToolBridge(monitor=SimpleNamespace(get_latest=lambda: snapshot, get_window=lambda seconds: [snapshot]),
                    situation_engine=None, guard=None,
                    executor=SimpleNamespace(execute_direct=forbidden_write, xp_host="127.0.0.1",
                                             xp_port=49009, timeout_ms=1000),
                    control_backend="jev_control", control_mode=ControlRuntimeMode.ACTIVE)
            runtime = bridge.control_runtime
            runtime.client._http.close()
            runtime.client._http = httpx.Client(transport=httpx.MockTransport(answer))
            clock = time.monotonic()

            def tick():
                nonlocal clock, snapshot
                clock += 0.6
                snapshot = replace(snapshot, timestamp_s=time.time())
                runtime._tick(clock)

            try:
                tick()
                result = bridge.replace_control_task("Climb to 6000", GOAL, expected_current_generation=None)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["low_level"], "autopilot")
                runtime._decide_once()
                tick()
                tick()
                self.assertEqual(stages, ["tactic", "autopilot"])
                self.assertTrue(runtime.status()["command_confirmed"])
                self.assertEqual(fake.values[READS["altitude_ft"]], 6000)
                self.assertEqual(fake.values[READS["airspeed_kts"]], 220)
                self.assertIn("sim/autopilot/level_change", fake.commands)
                self.assertEqual(fake.values["sim/flightmodel/engine/ENGN_thro_override"], -2)

                fake.values[READS["mode_bits"]] = 2 | ALT_HOLD
                before = (len(fake.writes), len(fake.commands))
                runtime._decide_once()
                tick()
                self.assertTrue(runtime.status()["command_confirmed"])
                self.assertEqual((len(fake.writes), len(fake.commands)), before)

                updated = {**GOAL, "objective": "Descend to 1500 and maintain", "targets": [
                    {**target, "value": 1500} if target["field"] == "altitude_ft" else target
                    for target in GOAL["targets"]]}
                result = bridge.replace_control_task("Descend to 1500", updated,
                    expected_current_generation=runtime.current_task().generation)
                self.assertTrue(result["ok"], result)
                runtime._decide_once()
                tick()
                tick()
                self.assertEqual(fake.values[READS["altitude_ft"]], 1500)
                self.assertEqual(fake.commands.count("sim/autopilot/level_change"), 2)
                self.assertTrue(runtime.status()["command_confirmed"])
                runtime.request_cancel("pilot_handoff")
                self.assertFalse(fake.values[READS["servos_on"]])
                self.assertFalse(fake.values[READS["autothrottle_on"]])

                runtime.mode = ControlRuntimeMode.SHADOW
                result = bridge.replace_control_task("Climb", GOAL, expected_current_generation=None)
                self.assertTrue(result["ok"], result)
                before = (len(fake.writes), len(fake.commands))
                runtime._decide_once()
                tick()
                self.assertEqual((len(fake.writes), len(fake.commands)), before)
                records = [json.loads(line) for line in runtime.trace_path.read_text(encoding="utf-8").splitlines()]
                self.assertTrue(any(row["event"] == "autopilot_feedback" for row in records))
            finally:
                runtime.stop()

    def test_c172_runway_rotation_native_ap_capture_update_and_handoff(self):
        fake = FakeXPC()
        fake.values[READS["ap_type"]] = 3  # Default analog C172: S-TEC without altitude preselection.
        snapshot = make_snapshot(altitude_ft=500, airspeed_kts=0, ground_speed_kts=0,
                                 pitch_deg=1, roll_deg=0, heading_magnetic_deg=85,
                                 on_ground_any=1, radio_altitude_ft=0, vertical_speed_fpm=0,
                                 throttle_cmd=0, park_brake_ratio=1, flight_time_s=0,
                                 sim_paused=0, sim_in_replay=0)
        direct = []

        def write(plan):
            direct.append({action.type.value: action.value for action in plan.actions})
            return SimpleNamespace(success=True, executed=list(direct[-1]), error=None)

        def answer(request):
            payload = json.loads(request.content)
            stage = next(iter(payload["questions"]))
            self.assertEqual(payload["state"]["summary"]["schema_version"], 2)
            if stage == "tactic":
                return httpx.Response(200, json={"answers": {
                    "tactic": {"choice": "follow_guidance", "confidence": 0.95},
                    "review": {"choice": "continue", "confidence": 0.95}}})
            options = payload["questions"][stage]["criteria"]
            choice = "takeoff" if "takeoff" in options else "heading_altitude_500"
            return httpx.Response(200, json={"answers": {stage: {"choice": choice, "confidence": 0.95}}})

        goal = {**GOAL, "objective": "Take off and climb to 1500 feet then maintain",
                "targets": [{"field": "altitude_ft", "value": 1500, "tolerance": 50},
                            {"field": "airspeed_kts", "value": 75, "tolerance": 5}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "TYPESAFE_API_KEY": "test-key", "JEV_LOW_LEVEL": "autopilot", "JEV_TRACE_DIR": directory,
            "COPILOT_PLANNING_AIRCRAFT": "C172", "JEV_AP_AUTOTHROTTLE": "auto",
            "JEV_AP_VS_OPTIONS_FPM": "-500,-250,0,250,500",
        }), redirect_stdout(io.StringIO()):
            adapter = XPlaneAutopilot(client=fake)
            with patch("agent_core.xplane_autopilot.XPlaneAutopilot", return_value=adapter):
                bridge = AgentToolBridge(monitor=SimpleNamespace(get_latest=lambda: snapshot, get_window=lambda seconds: [snapshot]),
                    situation_engine=None, guard=None,
                    executor=SimpleNamespace(execute_direct=write, xp_host="127.0.0.1", xp_port=49009, timeout_ms=1000),
                    control_backend="jev_control", control_mode=ControlRuntimeMode.ACTIVE)
            runtime = bridge.control_runtime
            runtime.client._http.close()
            runtime.client._http = httpx.Client(transport=httpx.MockTransport(answer))
            clock = time.monotonic()

            def tick(**state):
                nonlocal clock, snapshot
                clock += 0.1
                snapshot = replace(snapshot, timestamp_s=time.time(), flight_time_s=snapshot.flight_time_s + 0.1, **state)
                runtime._tick(clock)

            try:
                tick()
                self.assertFalse(adapter.read()["capabilities"]["altitude_capture"])
                self.assertNotIn("allowed_phases", bridge.planning_context({})["aircraft_profile"])
                result = bridge.replace_control_task("Take off and hold 1500", goal, expected_current_generation=None)
                self.assertTrue(result["ok"], result)
                runtime._decide_once()
                for _ in range(40):
                    tick()
                runtime._started_monotonic -= 120
                tick()
                self.assertFalse(runtime._replan_emitted)  # Elapsed time alone is not a strategy failure.
                self.assertEqual(runtime._adopted_plan_id, runtime._active.plan_id)
                self.assertEqual(runtime.assist.phase, "takeoff_roll")
                self.assertEqual(direct[-1]["set_pitch_cmd"], 0)
                self.assertEqual(direct[-1]["set_throttle"], 1)
                self.assertIn("release_brakes", direct[-1])
                for _ in range(10):
                    tick(airspeed_kts=56, roll_deg=5, heading_magnetic_deg=90)
                self.assertEqual(runtime.assist.phase, "rotation")
                self.assertGreater(direct[-1]["set_pitch_cmd"], 0)
                self.assertLess(direct[-1]["set_roll_cmd"], 0)
                self.assertLess(direct[-1]["set_rudder_cmd"], 0)
                tick(on_ground_any=0, radio_altitude_ft=50, altitude_ft=550, vertical_speed_fpm=500,
                     airspeed_kts=74, pitch_deg=7, roll_deg=0, heading_magnetic_deg=85)
                self.assertEqual(runtime.assist.phase, "initial_climb")
                before = len(direct)
                tick(radio_altitude_ft=110, altitude_ft=610)
                self.assertEqual(len(direct), before)
                self.assertIn("sim/autopilot/vertical_speed", fake.commands)
                self.assertNotIn("sim/autopilot/autothrottle_on", fake.commands)
                self.assertNotIn("sim/autopilot/altitude_arm", fake.commands)
                self.assertEqual(fake.values["sim/operation/override/override_joystick_pitch"], 0)
                for _ in range(10):
                    tick()
                self.assertTrue(runtime.status()["command_confirmed"])
                tick(altitude_ft=1495, vertical_speed_fpm=50, airspeed_kts=80)
                self.assertEqual(runtime.assist.phase, "altitude_hold")
                self.assertIn("sim/autopilot/altitude_hold", fake.commands)
                before = fake.commands.count("sim/autopilot/altitude_hold")
                for _ in range(10):
                    tick()
                self.assertEqual(fake.commands.count("sim/autopilot/altitude_hold"), before)
                self.assertLess(fake.values["sim/cockpit2/engine/actuators/throttle_ratio_all"], 1)
                runtime._authorization = replace(runtime._authorization, expires_at_s=time.time() - 1)
                self.assertIsNotNone(runtime.current_task())
                revised = {**goal, "targets": [{"field": "altitude_ft", "value": 1200, "tolerance": 50}]}
                result = bridge.replace_control_task("Descend to 1200", revised,
                    expected_current_generation=runtime.current_task().generation)
                self.assertTrue(result["ok"], result)
                runtime._decide_once()
                for _ in range(30):
                    tick()
                self.assertEqual(runtime.status()["effective_autopilot_command"]["targets"]["altitude_ft"], 1200)
                self.assertLess(fake.values[READS["vertical_speed_fpm"]], 0)
                runtime.request_cancel("pilot_handoff")
                self.assertFalse(fake.values[READS["servos_on"]])
                records = [json.loads(line) for line in runtime.trace_path.read_text(encoding="utf-8").splitlines()]
                phases = {row["local_controller"]["phase"] for row in records
                          if row["event"] == "autopilot_feedback" and row.get("local_controller")}
                self.assertTrue({"takeoff_roll", "rotation", "initial_climb", "altitude_hold"} <= phases)
            finally:
                runtime.stop()


if __name__ == "__main__":
    unittest.main()
