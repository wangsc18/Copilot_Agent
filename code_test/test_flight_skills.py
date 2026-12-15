import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from agent_core.control_authority import ControlRuntimeMode
from agent_core.flight_skill_runtime import FlightSkillRuntime
from agent_core.flight_skills import merge_amendment, parse_policy, skill_tool_schema
from agent_core.jev_control import parse_jev_goal
from agent_core.xplane_autopilot import ALT_ARM, READS, XPlaneAutopilot
from code_test.fixtures import make_snapshot
from code_test.test_jev_autopilot_runtime import FakeXPC
from tools.flight_skill_lab import check_case


CASE = Path(__file__).resolve().parents[1] / "policy_templates/flight_skills/takeoff_hold.json"


def amendment(*skills):
    return {"schema_version": 3, "objective": "Update requested resources only", "update": "amend",
            "initial_stage": "edit", "review_after_s": 60,
            "stages": [{"id": "edit", "intent": "Apply pilot correction", "skills": list(skills), "transitions": []}]}


class ToggleXPC(FakeXPC):
    def sendDREF(self, ref, value):
        if ref == READS["mode_bits"]:
            self.values[ref] = int(self.values[ref]) ^ int(value)
            self.writes.append((ref, value))
        else:
            super().sendDREF(ref, value)


class AtomicSkillIntegrationTest(unittest.TestCase):
    def test_incomplete_readback_during_apply_keeps_policy_and_recovers(self):
        from dataclasses import replace

        class DroppedReadXPC(ToggleXPC):
            reads = 0
            fail_at = None

            def getDREFs(self, refs):
                self.reads += 1
                rows = super().getDREFs(refs)
                return rows[:-1] if self.reads == self.fail_at else rows

        fake = DroppedReadXPC()
        fake.values[READS["ap_type"]] = 3
        state = make_snapshot(altitude_ft=500, airspeed_kts=75, heading_magnetic_deg=85,
                              on_ground_any=0, radio_altitude_ft=480, flight_time_s=10,
                              sim_paused=0, sim_in_replay=0, vertical_speed_fpm=500)
        policy = json.loads(CASE.read_text(encoding="utf-8"))["policy"]
        policy["stages"] = [policy["stages"][-1]]
        policy["initial_stage"] = policy["stages"][0]["id"]
        clock = 1000.0
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"COPILOT_PLANNING_AIRCRAFT": "C172"}), \
                patch("agent_core.xplane_autopilot.time.monotonic", side_effect=lambda: clock):
            runtime = FlightSkillRuntime(read_state=lambda: state, write_action=lambda plan: {"ok": True},
                autopilot=XPlaneAutopilot(client=fake), mode=ControlRuntimeMode.ACTIVE,
                decision_source="reference", trace_dir=temp)

            def tick():
                nonlocal clock, state
                clock += 0.6
                state = replace(state, timestamp_s=time.time(), flight_time_s=state.flight_time_s + 0.6)
                runtime._tick(clock)

            try:
                result = runtime.authorize_and_submit("Climb and hold", parse_jev_goal(policy),
                                                      expected_current_generation=None)
                self.assertTrue(result["ok"], result)
                tick()
                tick()
                self.assertTrue(runtime._confirmed)
                active = runtime._active
                disconnects = fake.commands.count("sim/autopilot/servos_off_any")
                runtime._effective_command = None
                fake.fail_at = fake.reads + 2  # Monitor read succeeds; apply's read fails.
                tick()
                self.assertIs(runtime._active, active)
                self.assertIn("expected 17 rows, received 16", runtime._feedback_error)
                self.assertFalse(runtime._confirmed)
                self.assertEqual(fake.values[READS["servos_on"]], 1)
                self.assertEqual(fake.commands.count("sim/autopilot/servos_off_any"), disconnects)
                tick()
                tick()
                self.assertIs(runtime._active, active)
                self.assertIsNone(runtime._feedback_error)
                self.assertTrue(runtime._confirmed)
                events = [json.loads(line)["event"] for line in runtime.trace_path.read_text(encoding="utf-8").splitlines()]
                self.assertIn("autopilot_readback_unavailable", events)
                self.assertIn("autopilot_readback_recovered", events)
                runtime.cancel("pilot_cancel")
                self.assertEqual(fake.values[READS["servos_on"]], 0)
            finally:
                runtime.stop()

    def test_unacknowledged_departure_handoff_retries_without_releasing_control(self):
        from dataclasses import replace

        class LostCommandsXPC(ToggleXPC):
            allow_modes = False

            def sendCOMM(self, command):
                self.commands.append(command)

            def sendDREF(self, ref, value):
                if ref == READS["mode_bits"] and not self.allow_modes:
                    self.writes.append((ref, value))
                    return
                super().sendDREF(ref, value)
                if ref == READS["flight_director_mode"]:
                    self.values[READS["servos_on"]] = int(value == 2 and self.allow_modes)

        fake = LostCommandsXPC()
        fake.values[READS["ap_type"]] = 3
        fake.values[READS["mode_bits"]] = 2097152
        state = make_snapshot(altitude_ft=20, airspeed_kts=0, heading_magnetic_deg=85,
            on_ground_any=1, radio_altitude_ft=0, flight_time_s=0,
            sim_paused=0, sim_in_replay=0, throttle_cmd=1, pitch_deg=1)
        written = []
        clock = 1000.0
        policy = json.loads(CASE.read_text(encoding="utf-8"))["policy"]
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"COPILOT_PLANNING_AIRCRAFT": "C172"}), \
                patch("agent_core.xplane_autopilot.time.monotonic", side_effect=lambda: clock):
            runtime = FlightSkillRuntime(read_state=lambda: state,
                write_action=lambda plan: (written.append(plan) or {"ok": True}),
                autopilot=XPlaneAutopilot(client=fake), mode=ControlRuntimeMode.ACTIVE,
                decision_source="reference", trace_dir=temp)

            def tick(**changes):
                nonlocal clock, state
                clock += 0.11
                state = replace(state, timestamp_s=time.time(), flight_time_s=state.flight_time_s + 0.11, **changes)
                runtime._tick(clock)

            try:
                self.assertTrue(runtime.authorize_and_submit("Take off", parse_jev_goal(policy),
                                                            expected_current_generation=None)["ok"])
                tick()
                tick(airspeed_kts=56)
                tick(on_ground_any=0, radio_altitude_ft=110, altitude_ft=130,
                     airspeed_kts=79, vertical_speed_fpm=500, pitch_deg=7)
                for _ in range(35):
                    tick()
                self.assertEqual(runtime._stage_id, "climb_hold")
                self.assertTrue(runtime.status()["handoff_pending"])
                self.assertTrue(runtime._manual_control)
                self.assertFalse(runtime._confirmed)
                self.assertGreater(len(written), 30)
                self.assertEqual({a.type.value: a.value for a in written[-1].actions}["set_throttle"], 1)
                self.assertEqual(fake.values["sim/operation/override/override_joystick_pitch"], 1)
                self.assertNotIn("sim/cockpit2/engine/actuators/throttle_ratio_all", fake.values)
                self.assertGreaterEqual(fake.commands.count("sim/autopilot/heading"), 2)
                self.assertLess(fake.commands.count("sim/autopilot/heading"), 5)
                records = [json.loads(line) for line in runtime.trace_path.read_text(encoding="utf-8").splitlines()]
                handoffs = [r for r in records if r["event"] == "autopilot_handoff"]
                self.assertTrue(any(r["result"].get("mode_transport") == "dataref_retry" for r in handoffs))
                self.assertTrue(all(r["status"] == "pending" for r in handoffs))
                self.assertIn("servos_off", handoffs[-1]["confirmation_errors"])

                fake.allow_modes = True
                for _ in range(15):
                    tick()
                self.assertFalse(runtime.status()["handoff_pending"])
                self.assertFalse(runtime._manual_control)
                self.assertTrue(runtime._confirmed)
                self.assertEqual(fake.values["sim/operation/override/override_joystick_pitch"], 0)
                self.assertLess(fake.values["sim/cockpit2/engine/actuators/throttle_ratio_all"], 1)
                before = (len(written), len(fake.commands))
                for _ in range(15):
                    tick()
                self.assertEqual((len(written), len(fake.commands)), before)

                # A later dropped mode must retry even though the target did not change.
                fake.values[READS["mode_bits"]] = 2097152
                fake.values[READS["servos_on"]] = 0
                for _ in range(40):
                    tick()
                self.assertTrue(runtime._confirmed)
                self.assertGreater(len(fake.commands), before[1])
                runtime.cancel("pilot_cancel")
                self.assertEqual(fake.values[READS["servos_on"]], 0)
            finally:
                runtime.stop()

    def test_departure_amendment_ownership_and_stale_jev(self):
        case = check_case(json.loads(CASE.read_text(encoding="utf-8")))
        self.assertEqual(skill_tool_schema()["function"]["name"], "execute_jev_goal")
        policy = parse_policy(case["policy"])
        altitude_edit = amendment({"skill": "altitude_capture", "params": {"altitude_ft": 1800, "max_vs_fpm": 500}})
        merged = merge_amendment(policy, altitude_edit, "roll")
        self.assertNotIn("altitude_capture", [s["skill"] for s in merged["stages"][0]["skills"]])
        self.assertEqual(merged["stages"][-1]["skills"][1]["params"]["altitude_ft"], 1800)
        conflict = copy.deepcopy(policy)
        conflict["stages"][-1]["skills"].append({"skill": "throttle_hold", "params": {"ratio": 1}})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            parse_policy(conflict)

        fake = ToggleXPC()
        fake.values[READS["ap_type"]] = 3
        state = make_snapshot(altitude_ft=500, airspeed_kts=0, heading_magnetic_deg=85,
                              on_ground_any=1, radio_altitude_ft=0, flight_time_s=0,
                              sim_paused=0, sim_in_replay=0, throttle_cmd=0)
        written = []
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"COPILOT_PLANNING_AIRCRAFT": "C172"}):
            runtime = FlightSkillRuntime(read_state=lambda: state,
                write_action=lambda plan: (written.append(plan) or {"ok": True}),
                autopilot=XPlaneAutopilot(client=fake), mode=ControlRuntimeMode.ACTIVE,
                decision_source="reference", trace_dir=temp)

            def tick(**changes):
                nonlocal state
                from dataclasses import replace
                state = replace(state, timestamp_s=time.time(), flight_time_s=state.flight_time_s + 0.1, **changes)
                runtime._tick(time.monotonic())

            try:
                result = runtime.authorize_and_submit("Take off and hold", parse_jev_goal(policy), expected_current_generation=None)
                self.assertTrue(result["ok"], result)
                task = runtime.current_task()
                tick()
                self.assertEqual(runtime._stage_id, "roll")
                self.assertEqual(len(written[-1].actions), 4)
                tick(airspeed_kts=56)
                self.assertEqual(runtime._stage_id, "rotation")
                tick(on_ground_any=0, radio_altitude_ft=120, airspeed_kts=75, vertical_speed_fpm=400)
                self.assertEqual(runtime._stage_id, "climb_hold")
                self.assertIn("sim/autopilot/servos_on", fake.commands)
                self.assertEqual(runtime._effective_command["targets"]["altitude_ft"], 1500)

                def amend(raw):
                    result = runtime.authorize_and_submit("Pilot amendment", parse_jev_goal(raw),
                                                          expected_current_generation=task.generation)
                    self.assertTrue(result["ok"], result)
                    self.assertEqual(runtime.current_task().task_id, task.task_id)
                    return result

                amend(amendment({"skill": "set_flaps", "params": {"ratio": 0.333}}))
                tick()
                flap_ref = "sim/flightmodel/controls/flaprqst"
                count = sum(ref == flap_ref for ref, _ in fake.writes)
                tick()
                self.assertEqual(sum(ref == flap_ref for ref, _ in fake.writes), count)
                self.assertEqual(runtime._effective_command["targets"]["altitude_ft"], 1500)

                fake.values[READS["mode_bits"]] |= ALT_ARM
                amend(amendment({"skill": "vertical_speed", "params": {"rate_fpm": -300}},
                                {"skill": "throttle_hold", "params": {"ratio": 0.25}}))
                tick()
                command = runtime._effective_command
                self.assertNotIn("altitude_ft", command["targets"])
                self.assertNotIn("airspeed_kts", command["targets"])
                self.assertFalse(fake.values[READS["mode_bits"]] & ALT_ARM)
                self.assertEqual(fake.values["sim/cockpit2/engine/actuators/throttle_ratio_all"], 0.25)

                previous = runtime._active
                invalid = runtime.authorize_and_submit("Bank", parse_jev_goal(amendment(
                    {"skill": "bank_hold", "params": {"bank_deg": 10}})), expected_current_generation=task.generation)
                self.assertFalse(invalid["ok"])
                self.assertIs(runtime._active, previous)

                runtime.decision_source = "jev"
                with patch.object(runtime.client, "configuration_error", return_value=None):
                    def choose(*args):
                        amend(altitude_edit)
                        return {"answers": {"flight_skill": {"choice": "review", "confidence": 0.99}}}
                    with patch.object(runtime.client, "_choose", side_effect=choose):
                        runtime._decide_once()
                records = [json.loads(line) for line in runtime.trace_path.read_text(encoding="utf-8").splitlines()]
                self.assertTrue(next(r for r in reversed(records) if r["event"] == "skill_decision")["discarded"])
                self.assertFalse(runtime._replan_emitted)
                tick()
                self.assertEqual(runtime._effective_command["targets"]["altitude_ft"], 1800)
                self.assertEqual(fake.values["sim/cockpit2/engine/actuators/throttle_ratio_all"], 0.25)
                runtime.cancel("pilot_cancel")
                self.assertIsNone(runtime._active)
                self.assertEqual(fake.values[READS["servos_on"]], 0)
            finally:
                runtime.stop()


if __name__ == "__main__":
    unittest.main()
