import pathlib
import sys
import time
import unittest
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    NumericRange,
    ReactivePolicyTuning,
)
from agent_core.control_authority import ControlRuntimeMode
from agent_core.control_sequence import CONTROL_CHANNELS
from agent_core.flight_policy import parse_flight_policy
from agent_core.flight_policy_runtime import FlightPolicyRuntime
from code_test.fixtures import make_snapshot


def _control_values(*, throttle=0.0):
    return {
        "set_pitch_cmd": 0.0,
        "set_roll_cmd": 0.0,
        "set_rudder_cmd": 0.0,
        "set_throttle": throttle,
        "set_speedbrake": 0.0,
        "set_flaps": 0.0,
        "set_gear": 1,
        "parkbrake": 0,
    }


def _constant_laws(*, throttle=0.0):
    return {
        name: {"kind": "constant", "value": value}
        for name, value in _control_values(throttle=throttle).items()
    }


def _feedback_policy(*, stable_ticks=2, timeout_ticks=20):
    controls = _constant_laws()
    controls["set_throttle"] = {
        "kind": "feedback",
        "state": "airspeed_kts",
        "target": 55.0,
        "kp": 0.02,
        "min": 0.0,
        "max": 1.0,
    }
    return parse_flight_policy(
        {
            "schema_version": 1,
            "tick_hz": 10,
            "name": "accelerate_to_55",
            "stages": [
                {
                    "name": "accelerate",
                    "controls": controls,
                    "until": {
                        "mode": "all",
                        "conditions": [
                            {
                                "state": "airspeed_kts",
                                "op": "gte",
                                "value": 55.0,
                                "stable_ticks": stable_ticks,
                            }
                        ],
                    },
                    "timeout_ticks": timeout_ticks,
                }
            ],
            "on_complete": _control_values(throttle=0.25),
            "on_timeout": _control_values(throttle=0.0),
        }
    )


def _duration_policy(*, throttle=0.6, duration_ticks=20, pitch=0.0, tuning=None):
    controls = _constant_laws(throttle=throttle)
    controls["set_pitch_cmd"] = {"kind": "constant", "value": pitch}
    return parse_flight_policy(
        {
            "schema_version": 1,
            "tick_hz": 10,
            "name": "timed_hold",
            "stages": [
                {
                    "name": "hold",
                    "controls": controls,
                    "duration_ticks": duration_ticks,
                }
            ],
            "on_complete": _control_values(throttle=0.0),
            "on_timeout": _control_values(throttle=0.0),
        },
        tuning,
    )


def _runtime_tuning(tuning_id, *, pitch_limit, pitch_slew):
    base = DEFAULT_REACTIVE_POLICY_TUNING
    return ReactivePolicyTuning(
        tuning_id=tuning_id,
        axis_output_limits={
            **base.axis_output_limits,
            "set_pitch_cmd": NumericRange(-pitch_limit, pitch_limit),
        },
        axis_slew_limits_per_s={
            **base.axis_slew_limits_per_s,
            "set_pitch_cmd": pitch_slew,
        },
        axis_gain_limits=base.axis_gain_limits,
        feedback_pair_gain_limits=base.feedback_pair_gain_limits,
        default_deadbands_by_state=base.default_deadbands_by_state,
        target_limits_by_state=base.target_limits_by_state,
        allow_unlisted_feedback_pairs=base.allow_unlisted_feedback_pairs,
        require_feedback_or_neutral_primary_until=(
            base.require_feedback_or_neutral_primary_until
        ),
        max_policy_stages=base.max_policy_stages,
        max_stage_ticks=base.max_stage_ticks,
        max_conditions_per_stage=base.max_conditions_per_stage,
        max_state_age_s=base.max_state_age_s,
    )


WIDE_RUNTIME_TUNING = _runtime_tuning(
    "runtime-wide-v1",
    pitch_limit=0.20,
    pitch_slew=0.12,
)
NARROW_RUNTIME_TUNING = _runtime_tuning(
    "runtime-narrow-v1",
    pitch_limit=0.08,
    pitch_slew=0.04,
)


def _until_policy(
    controls,
    *,
    stable_ticks=2,
    timeout_ticks=20,
    on_complete=None,
    on_timeout=None,
):
    return parse_flight_policy(
        {
            "schema_version": 1,
            "tick_hz": 10,
            "name": "custom_feedback",
            "stages": [
                {
                    "name": "control",
                    "controls": controls,
                    "until": {
                        "mode": "all",
                        "conditions": [
                            {
                                "state": "airspeed_kts",
                                "op": "gte",
                                "value": 55.0,
                                "stable_ticks": stable_ticks,
                            }
                        ],
                    },
                    "timeout_ticks": timeout_ticks,
                }
            ],
            "on_complete": on_complete or _control_values(throttle=0.25),
            "on_timeout": on_timeout or _control_values(throttle=0.0),
        }
    )


class TestFlightPolicyRuntime(unittest.TestCase):
    def _runtime(self, *, mode=ControlRuntimeMode.ACTIVE, airspeed=0.0, tuning=None):
        snapshot = make_snapshot(airspeed_kts=airspeed, timestamp_s=time.time() - 2.0)
        writes = []

        def write(plan):
            writes.append(plan)
            return {"ok": True, "executed": [action.type.value for action in plan.actions]}

        runtime = FlightPolicyRuntime(
            read_state=lambda: snapshot,
            write_action=write,
            mode=mode,
            max_state_age_s=10.0,
            tuning=tuning,
        )
        authorization = runtime.authorize_task("accelerate to 55 knots")
        return runtime, snapshot, writes, authorization

    @staticmethod
    def _set_clock(runtime, value=100.0):
        runtime._stage_started_monotonic = value
        runtime._policy_started_monotonic = value

    def test_feedback_output_changes_with_live_state_and_writes_all_channels(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=0.0)
        self.assertTrue(runtime.submit(_feedback_policy())["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        first_vector = runtime.status()["last_vector"]
        snapshot.airspeed_kts = 45.0
        snapshot.timestamp_s += 0.1
        runtime._tick(100.1)
        second_vector = runtime.status()["last_vector"]

        self.assertEqual(first_vector[3], 53)
        self.assertEqual(second_vector[3], 50)
        feedback = runtime.status()["last_frame"]["feedback"]["set_throttle"]
        self.assertEqual(feedback["raw_error"], 10.0)
        self.assertEqual(feedback["error"], 9.0)
        self.assertEqual(feedback["deadband"], 1.0)
        self.assertEqual(len(writes), 2)
        self.assertEqual(len(writes[-1].actions), 8)
        self.assertEqual(
            [action.type.value for action in writes[-1].actions],
            [
                "set_pitch_cmd",
                "set_roll_cmd",
                "set_rudder_cmd",
                "set_throttle",
                "set_speedbrake",
                "set_flaps",
                "set_gear",
                "set_park_brake",
            ],
        )
        self.assertEqual(len(CONTROL_CHANNELS), 8)

    def test_condition_requires_stable_ticks_before_completion(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=55.0)
        policy = _feedback_policy(stable_ticks=2)
        self.assertTrue(runtime.submit(policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        self.assertIsNotNone(runtime.status()["active_plan"])
        self.assertEqual(len(writes), 1)

        snapshot.timestamp_s += 0.1
        runtime._tick(100.1)

        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "policy_completed")
        self.assertEqual(writes[-1].actions[3].value, 0.25)
        events = runtime.drain_events()
        self.assertTrue(any(event.status == "completed" for event in events))

    def test_condition_counter_resets_when_state_leaves_target(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=55.0)
        self.assertTrue(runtime.submit(_feedback_policy(stable_ticks=2))["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        snapshot.airspeed_kts = 54.0
        snapshot.timestamp_s += 0.1
        runtime._tick(100.1)
        snapshot.airspeed_kts = 55.0
        snapshot.timestamp_s += 0.1
        runtime._tick(100.2)

        self.assertIsNotNone(runtime.status()["active_plan"])
        self.assertEqual(len(writes), 3)

    def test_repeated_snapshot_does_not_advance_stable_duration(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=55.0)
        self.assertTrue(runtime.submit(_feedback_policy(stable_ticks=2))["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        for now_monotonic in (100.03, 100.06, 100.09):
            runtime._tick(now_monotonic)

        self.assertIsNotNone(runtime.status()["active_plan"])
        self.assertEqual(len(writes), 4)

        snapshot.timestamp_s += 0.1
        runtime._tick(100.1)

        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "policy_completed")

    def test_stable_duration_is_equal_for_two_and_ten_hz_state_updates(self):
        def completion_elapsed_s(sample_interval_s):
            runtime, snapshot, _writes, _authorization = self._runtime(airspeed=55.0)
            self.assertTrue(runtime.submit(_feedback_policy(stable_ticks=6))["ok"])
            self._set_clock(runtime)
            initial_timestamp = snapshot.timestamp_s
            elapsed_s = 0.0
            runtime._tick(100.0)
            while runtime.status()["active_plan"] is not None and elapsed_s < 1.0:
                elapsed_s = round(elapsed_s + sample_interval_s, 6)
                snapshot.timestamp_s = initial_timestamp + elapsed_s
                runtime._tick(100.0 + elapsed_s)
            return elapsed_s

        self.assertAlmostEqual(completion_elapsed_s(0.1), 0.5)
        self.assertAlmostEqual(completion_elapsed_s(0.5), 0.5)

    def test_pid_uses_snapshot_interval_and_holds_duplicate_frame_output(self):
        controls = _constant_laws()
        controls["set_throttle"] = {
            "kind": "feedback",
            "state": "airspeed_kts",
            "target": 55.0,
            "kp": 0.0,
            "ki": 0.1,
            "kd": 0.0,
            "bias": 0.0,
            "min": 0.0,
            "max": 1.0,
            "deadband": 0.0,
        }
        runtime, snapshot, _writes, _authorization = self._runtime(airspeed=54.0)
        snapshot.throttle_cmd = 0.0
        snapshot.throttle_used_ratio = 0.0
        self.assertTrue(runtime.submit(_until_policy(controls))["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        self.assertEqual(runtime.status()["last_vector"][3], 0)

        snapshot.timestamp_s += 0.5
        runtime._tick(100.1)
        feedback = runtime.status()["last_frame"]["feedback"]["set_throttle"]
        self.assertAlmostEqual(feedback["sample_dt"], 0.5)
        self.assertAlmostEqual(feedback["integral"], 0.5)
        self.assertEqual(runtime.status()["last_vector"][3], 3)

        runtime._tick(100.2)
        repeated = runtime.status()["last_frame"]["feedback"]["set_throttle"]
        self.assertFalse(repeated["new_snapshot"])
        self.assertTrue(repeated["held_previous_output"])
        self.assertIsNone(repeated["sample_dt"])
        self.assertAlmostEqual(repeated["integral"], 0.5)
        self.assertEqual(runtime.status()["last_vector"][3], 3)

    def test_regressed_snapshot_timestamp_fails_active_policy(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=0.0)
        self.assertTrue(runtime.submit(_feedback_policy())["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        snapshot.timestamp_s -= 0.1
        runtime._tick(100.1)

        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "state_timestamp_regressed")
        self.assertEqual(len(writes[-1].actions), 4)
        events = runtime.drain_events()
        self.assertTrue(any(event.reason == "state_timestamp_regressed" for event in events))

    def test_non_finite_snapshot_timestamp_fails_before_control_computation(self):
        for invalid_timestamp in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(timestamp=invalid_timestamp):
                runtime, snapshot, writes, _authorization = self._runtime(airspeed=0.0)
                self.assertTrue(runtime.submit(_feedback_policy())["ok"])
                self._set_clock(runtime)
                snapshot.timestamp_s = invalid_timestamp

                runtime._tick(100.0)

                self.assertIsNone(runtime.status()["active_plan"])
                self.assertEqual(runtime.status()["reason"], "state_timestamp_invalid")
                self.assertIsNone(runtime.status()["last_frame"])
                self.assertEqual(len(writes), 1)
                self.assertEqual(len(writes[0].actions), 4)

    def test_future_snapshot_timestamp_fails_before_control_computation(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=0.0)
        self.assertTrue(runtime.submit(_feedback_policy())["ok"])
        self._set_clock(runtime)
        snapshot.timestamp_s = time.time() + 1.0

        runtime._tick(100.0)

        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "state_timestamp_future")
        self.assertIsNone(runtime.status()["last_frame"])
        self.assertEqual(len(writes), 1)
        self.assertEqual(len(writes[0].actions), 4)

    def test_stage_timeout_emits_failure_and_timeout_vector(self):
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=0.0)
        policy = _feedback_policy(timeout_ticks=2)
        self.assertTrue(runtime.submit(policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        snapshot.timestamp_s += 0.1
        runtime._tick(100.21)

        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "stage_timeout")
        self.assertEqual(writes[-1].actions[3].value, 0.0)
        events = runtime.drain_events()
        self.assertTrue(
            any(event.status == "failed" and event.reason == "stage_timeout" for event in events)
        )

    def test_primary_axes_use_default_slew_limits(self):
        controls = _constant_laws(throttle=0.6)
        controls["set_pitch_cmd"] = {"kind": "constant", "value": 0.20}
        controls["set_roll_cmd"] = {"kind": "constant", "value": 0.30}
        controls["set_rudder_cmd"] = {"kind": "constant", "value": 0.30}
        policy = parse_flight_policy(
            {
                "schema_version": 1,
                "tick_hz": 10,
                "name": "bounded_axes",
                "stages": [
                    {
                        "name": "move_axes",
                        "controls": controls,
                        "duration_ticks": 20,
                    }
                ],
                "on_complete": _control_values(),
                "on_timeout": _control_values(),
            }
        )
        runtime, _snapshot, _writes, _authorization = self._runtime(airspeed=0.0)
        self.assertTrue(runtime.submit(policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        first_status = runtime.status()
        self.assertEqual(first_status["last_vector"][:3], [1, 2, 2])
        first_feedback = first_status["last_frame"]["feedback"]
        expected = {
            "set_pitch_cmd": (0.12, 0.012),
            "set_roll_cmd": (0.18, 0.018),
            "set_rudder_cmd": (0.18, 0.018),
        }
        for channel, (slew_rate, output) in expected.items():
            with self.subTest(channel=channel):
                self.assertAlmostEqual(first_feedback[channel]["slew_rate"], slew_rate)
                self.assertAlmostEqual(first_feedback[channel]["output"], output)

        runtime._tick(100.1)
        self.assertEqual(runtime.status()["last_vector"][:3], [2, 4, 4])

    def test_non_primary_channels_start_from_measured_configuration(self):
        controls = _constant_laws(throttle=1.0)
        controls["set_speedbrake"] = {"kind": "constant", "value": 0.0}
        controls["set_flaps"] = {"kind": "constant", "value": 0.0}
        policy = parse_flight_policy(
            {
                "schema_version": 1,
                "tick_hz": 10,
                "name": "smooth_configuration_takeover",
                "stages": [
                    {
                        "name": "take_over",
                        "controls": controls,
                        "duration_ticks": 20,
                    }
                ],
                "on_complete": _control_values(),
                "on_timeout": _control_values(),
            }
        )
        runtime, snapshot, _writes, _authorization = self._runtime(airspeed=90.0)
        snapshot.throttle_cmd = 0.62
        snapshot.throttle_used_ratio = 0.62
        snapshot.speedbrake_ratio = 0.30
        snapshot.flaps_ratio = 0.40
        self.assertTrue(runtime.submit(policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)

        vector = runtime.status()["last_vector"]
        self.assertEqual(vector[3:6], [65, 25, 38])
        feedback = runtime.status()["last_frame"]["feedback"]
        self.assertAlmostEqual(feedback["set_throttle"]["output"], 0.65)
        self.assertAlmostEqual(feedback["set_speedbrake"]["output"], 0.25)
        self.assertAlmostEqual(feedback["set_flaps"]["output"], 0.38)

    def test_atomic_replacement_preserves_previous_output_for_bumpless_transfer(self):
        runtime, _snapshot, _writes, initial = self._runtime(airspeed=90.0)
        first = runtime.authorize_and_submit(
            "increase power",
            _duration_policy(throttle=0.9, duration_ticks=100),
            expected_current_generation=initial.generation,
        )
        self.assertTrue(first["ok"])
        self._set_clock(runtime)
        for index in range(10):
            runtime._tick(100.0 + index / 10.0)
        self.assertEqual(runtime.status()["last_vector"][3], 80)

        replacement = runtime.authorize_and_submit(
            "reduce power",
            _duration_policy(throttle=0.1, duration_ticks=100),
            expected_current_generation=first["task_generation"],
        )
        self.assertTrue(replacement["ok"])
        self.assertEqual(replacement["disposition"], "replaced")
        self._set_clock(runtime, 200.0)

        runtime._tick(200.0)

        self.assertEqual(runtime.status()["last_vector"][3], 77)

    def test_in_task_replacement_preserves_previous_output_for_bumpless_transfer(self):
        runtime, _snapshot, _writes, authorization = self._runtime(airspeed=90.0)
        first_policy = _duration_policy(throttle=0.9, duration_ticks=100)
        self.assertTrue(
            runtime.submit(
                first_policy,
                expected_task_generation=authorization.generation,
            )["ok"]
        )
        self._set_clock(runtime)
        for index in range(10):
            runtime._tick(100.0 + index / 10.0)
        self.assertEqual(runtime.status()["last_vector"][3], 80)

        result = runtime.submit(
            _duration_policy(throttle=0.1, duration_ticks=100),
            expected_task_generation=authorization.generation,
            predecessor_plan_id=first_policy.plan_id,
            replace_active=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["disposition"], "replaced")
        self._set_clock(runtime, 200.0)

        runtime._tick(200.0)

        self.assertEqual(runtime.status()["last_vector"][3], 77)

    def test_runtime_instances_keep_independent_tuning(self):
        wide_runtime, _wide_snapshot, _wide_writes, _ = self._runtime(
            tuning=WIDE_RUNTIME_TUNING
        )
        narrow_runtime, _narrow_snapshot, _narrow_writes, _ = self._runtime(
            tuning=NARROW_RUNTIME_TUNING
        )
        wide_policy = _duration_policy(
            pitch=0.08,
            tuning=WIDE_RUNTIME_TUNING,
        )
        narrow_policy = _duration_policy(
            pitch=0.08,
            tuning=NARROW_RUNTIME_TUNING,
        )
        self.assertTrue(wide_runtime.submit(wide_policy)["ok"])
        self.assertTrue(narrow_runtime.submit(narrow_policy)["ok"])
        self._set_clock(wide_runtime)
        self._set_clock(narrow_runtime)

        for index in range(5):
            now = 100.0 + index / 10.0
            wide_runtime._tick(now)
            narrow_runtime._tick(now)

        wide_feedback = wide_runtime.status()["last_frame"]["feedback"]["set_pitch_cmd"]
        narrow_feedback = narrow_runtime.status()["last_frame"]["feedback"]["set_pitch_cmd"]
        self.assertAlmostEqual(wide_feedback["output"], 0.06)
        self.assertAlmostEqual(narrow_feedback["output"], 0.02)
        self.assertEqual(
            wide_runtime.status()["reactive_tuning_id"],
            WIDE_RUNTIME_TUNING.tuning_id,
        )
        self.assertEqual(
            narrow_runtime.status()["reactive_tuning_id"],
            NARROW_RUNTIME_TUNING.tuning_id,
        )

    def test_runtime_rejects_policy_from_different_tuning(self):
        runtime, _snapshot, writes, _ = self._runtime(tuning=NARROW_RUNTIME_TUNING)
        policy = _duration_policy(pitch=0.08, tuning=WIDE_RUNTIME_TUNING)

        result = runtime.submit(policy)

        self.assertEqual(result["error"], "policy_tuning_mismatch")
        self.assertEqual(result["policy_tuning_id"], WIDE_RUNTIME_TUNING.tuning_id)
        self.assertEqual(result["runtime_tuning_id"], NARROW_RUNTIME_TUNING.tuning_id)
        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(writes, [])

    def test_runtime_enforces_its_tuning_after_parser_is_bypassed(self):
        parsed = _duration_policy(
            pitch=0.08,
            duration_ticks=100,
            tuning=NARROW_RUNTIME_TUNING,
        )
        stage = parsed.stages[0]
        controls = dict(stage.controls)
        controls["set_pitch_cmd"] = replace(controls["set_pitch_cmd"], value=0.20)
        bypassed = replace(parsed, stages=(replace(stage, controls=controls),))
        runtime, _snapshot, _writes, _ = self._runtime(tuning=NARROW_RUNTIME_TUNING)
        self.assertTrue(runtime.submit(bypassed)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)

        feedback = runtime.status()["last_frame"]["feedback"]["set_pitch_cmd"]
        self.assertAlmostEqual(feedback["bounded_desired_output"], 0.08)
        self.assertAlmostEqual(feedback["slew_rate"], 0.04)
        self.assertAlmostEqual(feedback["output"], 0.004)

    def test_runtime_caps_bypassed_primary_axis_slew_rate(self):
        controls = _constant_laws()
        controls["set_pitch_cmd"] = {
            "kind": "feedback",
            "state": "airspeed_kts",
            "target": 75.0,
            "kp": -0.01,
            "ki": 0.0,
            "kd": 0.0,
            "bias": 0.0,
            "min": -0.15,
            "max": 0.15,
            "slew_rate": 0.10,
        }
        parsed_policy = _until_policy(controls)
        parsed_stage = parsed_policy.stages[0]
        bypassed_controls = dict(parsed_stage.controls)
        bypassed_controls["set_pitch_cmd"] = replace(
            bypassed_controls["set_pitch_cmd"],
            slew_rate=1.0,
        )
        bypassed_policy = replace(
            parsed_policy,
            stages=(replace(parsed_stage, controls=bypassed_controls),),
        )
        runtime, _snapshot, _writes, _authorization = self._runtime(airspeed=0.0)
        self.assertTrue(runtime.submit(bypassed_policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)

        feedback = runtime.status()["last_frame"]["feedback"]["set_pitch_cmd"]
        self.assertAlmostEqual(feedback["slew_rate"], 0.12)
        self.assertAlmostEqual(feedback["output"], -0.012)
        self.assertEqual(runtime.status()["last_vector"][0], -1)

    def test_timeout_writes_only_dynamic_channels_and_preserves_configuration(self):
        controls = _constant_laws(throttle=0.6)
        controls["set_speedbrake"] = {"kind": "constant", "value": 0.4}
        controls["set_flaps"] = {"kind": "constant", "value": 0.3}
        controls["set_gear"] = {"kind": "constant", "value": 0}
        controls["parkbrake"] = {"kind": "constant", "value": 1}
        on_timeout = _control_values(throttle=0.15)
        policy = _until_policy(
            controls,
            timeout_ticks=2,
            on_timeout=on_timeout,
        )
        runtime, snapshot, writes, _authorization = self._runtime(airspeed=0.0)
        self.assertTrue(runtime.submit(policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)
        self.assertEqual(len(writes[-1].actions), 8)
        snapshot.timestamp_s += 0.1
        runtime._tick(100.21)

        terminal_write = writes[-1]
        self.assertEqual(
            [action.type.value for action in terminal_write.actions],
            ["set_pitch_cmd", "set_roll_cmd", "set_rudder_cmd", "set_throttle"],
        )
        self.assertEqual(terminal_write.actions[-1].value, 0.15)
        self.assertEqual(runtime.status()["last_vector"], [0, 0, 0, 15, 5, 2, 0, 1])
        failed_event = next(
            event
            for event in runtime.drain_events()
            if event.status == "failed" and event.reason == "stage_timeout"
        )
        self.assertEqual(
            failed_event.details["terminal_write_channels"],
            ["set_pitch_cmd", "set_roll_cmd", "set_rudder_cmd", "set_throttle"],
        )
        self.assertEqual(
            failed_event.details["preserved_channels"],
            ["set_speedbrake", "set_flaps", "set_gear", "parkbrake"],
        )

    def test_immediate_completion_never_writes_terminal_configuration(self):
        on_complete = _control_values(throttle=0.15)
        on_complete.update(
            {
                "set_speedbrake": 1.0,
                "set_flaps": 1.0,
                "set_gear": 0,
                "parkbrake": 1,
            }
        )
        runtime, _snapshot, writes, _authorization = self._runtime(airspeed=55.0)
        policy = _until_policy(
            _constant_laws(),
            stable_ticks=1,
            on_complete=on_complete,
        )
        self.assertTrue(runtime.submit(policy)["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)

        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(
            [action.type.value for action in writes[0].actions],
            ["set_pitch_cmd", "set_roll_cmd", "set_rudder_cmd", "set_throttle"],
        )

    def test_shadow_mode_computes_vector_without_writing(self):
        runtime, _snapshot, writes, _authorization = self._runtime(
            mode=ControlRuntimeMode.SHADOW,
            airspeed=0.0,
        )
        self.assertTrue(runtime.submit(_feedback_policy())["ok"])
        self._set_clock(runtime)

        runtime._tick(100.0)

        self.assertEqual(writes, [])
        self.assertEqual(runtime.status()["last_vector"][3], 53)
        self.assertEqual(runtime.status()["authority"], "shadow")

    def test_submit_rejects_stale_task_generation(self):
        runtime, _snapshot, writes, first = self._runtime()
        second = runtime.authorize_task("maintain wings level while accelerating")

        result = runtime.submit(
            _duration_policy(),
            expected_task_generation=first.generation,
        )

        self.assertGreater(second.generation, first.generation)
        self.assertEqual(result, {"ok": False, "error": "stale_task_generation"})
        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(writes, [])

    def test_new_task_replaces_active_policy_and_records_previous_context(self):
        runtime, _snapshot, writes, first = self._runtime()
        policy = _duration_policy()
        self.assertTrue(
            runtime.submit(policy, expected_task_generation=first.generation)["ok"]
        )

        second = runtime.authorize_task("level off now")

        status = runtime.status()
        self.assertEqual(second.previous_description, first.description)
        self.assertEqual(second.previous_plan["plan_id"], policy.plan_id)
        self.assertIsNone(status["active_plan"])
        self.assertEqual(status["reason"], "task_replaced")
        self.assertEqual(len(writes), 1)
        self.assertEqual(len(writes[0].actions), 3)
        events = runtime.drain_events()
        self.assertTrue(
            any(
                event.status == "aborted"
                and event.reason == "task_replaced"
                and event.task_id == first.task_id
                for event in events
            )
        )

    def test_authorize_and_submit_atomically_replaces_task_and_policy(self):
        runtime, _snapshot, writes, previous_auth = self._runtime()
        previous_policy = _duration_policy(throttle=0.4)
        next_policy = _duration_policy(throttle=0.2)
        self.assertTrue(runtime.submit(previous_policy)["ok"])
        runtime.drain_events()

        result = runtime.authorize_and_submit(
            "level off now",
            next_policy,
            source="control_planner",
            expected_current_generation=previous_auth.generation,
        )

        current = runtime.current_task()
        self.assertTrue(result["ok"])
        self.assertEqual(result["disposition"], "replaced")
        self.assertEqual(current.task_id, result["task_id"])
        self.assertEqual(current.generation, previous_auth.generation + 1)
        self.assertEqual(current.previous_description, previous_auth.description)
        self.assertEqual(current.previous_plan["plan_id"], previous_policy.plan_id)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], next_policy.plan_id)
        self.assertEqual(writes, [])
        events = runtime.drain_events()
        self.assertTrue(any(event.reason == "task_replaced" for event in events))
        self.assertTrue(any(event.reason == "policy_replaced" for event in events))

    def test_authorize_and_submit_stale_generation_has_no_side_effects(self):
        runtime, _snapshot, writes, previous_auth = self._runtime()
        previous_policy = _duration_policy(throttle=0.4)
        self.assertTrue(runtime.submit(previous_policy)["ok"])
        runtime.drain_events()

        result = runtime.authorize_and_submit(
            "level off now",
            _duration_policy(throttle=0.2),
            expected_current_generation=previous_auth.generation + 1,
        )

        current = runtime.current_task()
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "stale_task_generation")
        self.assertEqual(current.task_id, previous_auth.task_id)
        self.assertEqual(current.generation, previous_auth.generation)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], previous_policy.plan_id)
        self.assertEqual(runtime.drain_events(), [])
        self.assertEqual(writes, [])

    def test_authorize_and_submit_tuning_mismatch_preserves_existing_state(self):
        runtime, _snapshot, writes, previous_auth = self._runtime()
        previous_policy = _duration_policy(throttle=0.4)
        self.assertTrue(runtime.submit(previous_policy)["ok"])
        invalid_policy = replace(
            _duration_policy(throttle=0.2),
            tuning_id="different-aircraft-tuning",
        )
        runtime.drain_events()

        result = runtime.authorize_and_submit(
            "level off now",
            invalid_policy,
            expected_current_generation=previous_auth.generation,
        )

        current = runtime.current_task()
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "policy_tuning_mismatch")
        self.assertEqual(current.task_id, previous_auth.task_id)
        self.assertEqual(current.generation, previous_auth.generation)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], previous_policy.plan_id)
        self.assertEqual(runtime.drain_events(), [])
        self.assertEqual(writes, [])


if __name__ == "__main__":
    unittest.main()
