import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    FeedbackGainLimits,
    NumericRange,
    ReactivePolicyTuning,
)
from agent_core.control_sequence import CONTROL_CHANNELS, decode_control_plan
from agent_core.flight_policy import (
    ConstantLaw,
    FeedbackLaw,
    flight_policy_tool_schema,
    parse_flight_policy,
)
from agent_core.timed_control_program import compile_timed_control_program


def _control_values(*, throttle=0.4):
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


def _constant_laws(*, throttle=0.4):
    return {
        name: {"kind": "constant", "value": value}
        for name, value in _control_values(throttle=throttle).items()
    }


def _policy_payload():
    controls = _constant_laws()
    controls["set_throttle"] = {
        "kind": "feedback",
        "state": "airspeed_kts",
        "target": 55.0,
        "kp": 0.02,
        "ki": 0.0,
        "kd": 0.0,
        "bias": 0.0,
        "min": 0.0,
        "max": 1.0,
        "integral_limit": 100.0,
        "error_mode": "linear",
    }
    return {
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
                            "stable_ticks": 3,
                        }
                    ],
                },
                "timeout_ticks": 150,
            }
        ],
        "on_complete": _control_values(throttle=0.3),
        "on_timeout": _control_values(throttle=0.0),
    }


def _compact_policy_payload():
    return {
        "schema_version": 2,
        "tick_hz": 10,
        "name": "accelerate_to_55_compact",
        "baseline": [0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 1, 0],
        "stages": [
            {
                "name": "accelerate",
                "controls": {
                    "set_throttle": {
                        "kind": "feedback",
                        "state": "airspeed_kts",
                        "target": 55.0,
                        "kp": 0.02,
                        "min": 0.0,
                        "max": 1.0,
                    }
                },
                "until": {
                    "mode": "all",
                    "conditions": [
                        {
                            "state": "airspeed_kts",
                            "op": "gte",
                            "value": 55.0,
                            "stable_ticks": 3,
                        }
                    ],
                },
                "timeout_ticks": 150,
            }
        ],
        "on_complete": [0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 1, 0],
    }


def _synthetic_tuning(
    tuning_id,
    *,
    pitch_limit,
    pitch_slew,
    pitch_kp_max,
    pitch_deadband,
    allow_airspeed_to_pitch,
    max_policy_stages,
    max_stage_ticks,
):
    base = DEFAULT_REACTIVE_POLICY_TUNING
    zero = NumericRange(0.0, 0.0)
    pitch_pairs = {
        "pitch_deg": FeedbackGainLimits(
            kp=NumericRange(0.0, pitch_kp_max, exclusive_minimum=True),
            ki=zero,
            kd=zero,
        )
    }
    if allow_airspeed_to_pitch:
        pitch_pairs["airspeed_kts"] = FeedbackGainLimits(
            kp=NumericRange(-0.03, 0.0, exclusive_maximum=True),
            ki=zero,
            kd=zero,
        )
    generic_gain = FeedbackGainLimits(kp=NumericRange(-10.0, 10.0))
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
        axis_gain_limits={
            **base.axis_gain_limits,
            "set_pitch_cmd": FeedbackGainLimits(
                kp=NumericRange(-0.03, pitch_kp_max),
                ki=zero,
                kd=zero,
            ),
        },
        feedback_pair_gain_limits={
            "set_pitch_cmd": pitch_pairs,
            "set_throttle": {"airspeed_kts": generic_gain},
        },
        default_deadbands_by_state={
            **base.default_deadbands_by_state,
            "pitch_deg": pitch_deadband,
        },
        target_limits_by_state={
            "pitch_deg": NumericRange(-8.0, 8.0),
            "airspeed_kts": NumericRange(40.0, 120.0),
        },
        allow_unlisted_feedback_pairs=False,
        require_feedback_or_neutral_primary_until=True,
        max_policy_stages=max_policy_stages,
        max_stage_ticks=max_stage_ticks,
        max_conditions_per_stage=4,
        max_state_age_s=1.0,
    )


WIDE_TUNING = _synthetic_tuning(
    "synthetic-wide-v1",
    pitch_limit=0.20,
    pitch_slew=0.12,
    pitch_kp_max=0.08,
    pitch_deadband=0.25,
    allow_airspeed_to_pitch=True,
    max_policy_stages=8,
    max_stage_ticks=1200,
)
NARROW_TUNING = _synthetic_tuning(
    "synthetic-narrow-v1",
    pitch_limit=0.08,
    pitch_slew=0.04,
    pitch_kp_max=0.02,
    pitch_deadband=1.0,
    allow_airspeed_to_pitch=False,
    max_policy_stages=2,
    max_stage_ticks=100,
)


class TestFlightPolicyParsing(unittest.TestCase):
    def test_v1_complete_policy_remains_parseable(self):
        plan = parse_flight_policy(_policy_payload())

        self.assertEqual(plan.name, "accelerate_to_55")
        self.assertEqual(tuple(plan.stages[0].controls), CONTROL_CHANNELS)
        self.assertEqual(len(plan.stages[0].controls), 8)
        self.assertIsInstance(plan.stages[0].controls["set_throttle"], FeedbackLaw)
        self.assertEqual(plan.stages[0].conditions[0].stable_ticks, 3)
        self.assertEqual(plan.on_complete, (0, 0, 0, 30, 0, 0, 1, 0))

    def test_compact_v2_sparse_controls_expand_to_eight_channels(self):
        payload = _compact_policy_payload()

        plan = parse_flight_policy(payload)
        controls = plan.stages[0].controls

        self.assertEqual(tuple(controls), CONTROL_CHANNELS)
        self.assertEqual(len(controls), 8)
        self.assertIsInstance(controls["set_throttle"], FeedbackLaw)
        self.assertEqual(controls["set_throttle"].target, 55.0)
        for channel, expected in zip(
            CONTROL_CHANNELS,
            payload["baseline"],
            strict=True,
        ):
            if channel == "set_throttle":
                continue
            self.assertIsInstance(controls[channel], ConstantLaw)
            self.assertEqual(controls[channel].value, expected)

    def test_compact_v2_feedback_bias_defaults_to_channel_baseline(self):
        payload = _compact_policy_payload()

        implicit = parse_flight_policy(payload)
        implicit_law = implicit.stages[0].controls["set_throttle"]

        self.assertIsInstance(implicit_law, FeedbackLaw)
        self.assertEqual(implicit_law.bias, 0.4)

        payload["stages"][0]["controls"]["set_throttle"]["bias"] = 0.25
        explicit = parse_flight_policy(payload)
        explicit_law = explicit.stages[0].controls["set_throttle"]

        self.assertIsInstance(explicit_law, FeedbackLaw)
        self.assertEqual(explicit_law.bias, 0.25)

    def test_compact_v2_each_stage_expands_from_baseline_independently(self):
        payload = _compact_policy_payload()
        payload["stages"] = [
            {
                "name": "first",
                "controls": {
                    "set_roll_cmd": 0.1,
                    "set_throttle": 0.8,
                },
                "duration_ticks": 10,
            },
            {
                "name": "second",
                "controls": {"set_pitch_cmd": 0.05},
                "duration_ticks": 10,
            },
        ]

        plan = parse_flight_policy(payload)
        first, second = plan.stages

        self.assertEqual(first.controls["set_roll_cmd"].value, 0.1)
        self.assertEqual(first.controls["set_throttle"].value, 0.8)
        self.assertEqual(second.controls["set_pitch_cmd"].value, 0.05)
        self.assertEqual(second.controls["set_roll_cmd"].value, 0.0)
        self.assertEqual(second.controls["set_throttle"].value, 0.4)
        self.assertEqual(tuple(second.controls), CONTROL_CHANNELS)

    def test_compact_v2_on_timeout_defaults_to_on_complete(self):
        payload = _compact_policy_payload()
        self.assertNotIn("on_timeout", payload)

        plan = parse_flight_policy(payload)

        self.assertEqual(plan.on_timeout, plan.on_complete)

    def test_tool_schema_advertises_compact_v2_sparse_controls(self):
        schema = flight_policy_tool_schema()["function"]["parameters"]
        stage = schema["properties"]["stages"]["items"]
        controls = stage["properties"]["controls"]

        self.assertEqual(schema["properties"]["schema_version"]["enum"], [2])
        self.assertIn("baseline", schema["required"])
        self.assertNotIn("required", controls)
        self.assertEqual(tuple(controls["properties"]), CONTROL_CHANNELS)
        self.assertFalse(controls["additionalProperties"])

    def test_pitch_feedback_schema_exposes_state_specific_gain_signs(self):
        schema = flight_policy_tool_schema()["function"]["parameters"]
        stage = schema["properties"]["stages"]["items"]
        pitch_law = stage["properties"]["controls"]["properties"]["set_pitch_cmd"]
        feedback = pitch_law["oneOf"][1]
        branches = feedback["allOf"][0]["oneOf"]
        by_state = {
            branch["properties"]["state"]["enum"][0]: branch["properties"]["kp"]
            for branch in branches
        }

        self.assertEqual(by_state["airspeed_kts"]["exclusiveMaximum"], 0.0)
        self.assertEqual(by_state["airspeed_kts"]["minimum"], -0.03)
        self.assertEqual(by_state["pitch_deg"]["exclusiveMinimum"], 0.0)
        self.assertEqual(by_state["pitch_deg"]["maximum"], 0.08)

    def test_feedback_deadband_defaults_by_state_and_round_trips(self):
        payload = _policy_payload()
        plan = parse_flight_policy(payload)
        throttle_law = plan.stages[0].controls["set_throttle"]

        self.assertIsInstance(throttle_law, FeedbackLaw)
        self.assertEqual(throttle_law.deadband, 1.0)
        self.assertEqual(
            plan.to_dict(include_runtime_id=False)["stages"][0]["controls"]["set_throttle"][
                "deadband"
            ],
            1.0,
        )

        payload["stages"][0]["controls"]["set_throttle"]["deadband"] = 2.5
        explicit_plan = parse_flight_policy(payload)
        self.assertEqual(explicit_plan.stages[0].controls["set_throttle"].deadband, 2.5)

    def test_default_tuning_is_explicitly_backward_compatible(self):
        implicit = parse_flight_policy(_policy_payload())
        explicit = parse_flight_policy(
            _policy_payload(),
            DEFAULT_REACTIVE_POLICY_TUNING,
        )

        self.assertEqual(
            implicit.to_dict(include_runtime_id=False),
            explicit.to_dict(include_runtime_id=False),
        )
        self.assertEqual(
            flight_policy_tool_schema(),
            flight_policy_tool_schema(DEFAULT_REACTIVE_POLICY_TUNING),
        )

    def test_schema_and_parser_share_synthetic_tuning_limits(self):
        wide_schema = flight_policy_tool_schema(WIDE_TUNING)["function"]["parameters"]
        narrow_schema = flight_policy_tool_schema(NARROW_TUNING)["function"]["parameters"]
        wide_pitch = wide_schema["properties"]["stages"]["items"]["properties"][
            "controls"
        ]["properties"]["set_pitch_cmd"]
        narrow_pitch = narrow_schema["properties"]["stages"]["items"]["properties"][
            "controls"
        ]["properties"]["set_pitch_cmd"]

        self.assertEqual(wide_pitch["oneOf"][0]["maximum"], 0.20)
        self.assertEqual(narrow_pitch["oneOf"][0]["maximum"], 0.08)
        self.assertEqual(
            wide_pitch["oneOf"][1]["properties"]["slew_rate"]["maximum"],
            0.12,
        )
        self.assertEqual(
            narrow_pitch["oneOf"][1]["properties"]["slew_rate"]["maximum"],
            0.04,
        )
        self.assertEqual(
            narrow_pitch["oneOf"][1]["properties"]["state"]["enum"],
            ["pitch_deg"],
        )
        narrow_pitch_branch = narrow_pitch["oneOf"][1]["allOf"][0]["oneOf"][0]
        self.assertEqual(narrow_pitch_branch["properties"]["kp"]["maximum"], 0.02)
        self.assertEqual(narrow_pitch_branch["properties"]["target"]["minimum"], -8.0)
        self.assertEqual(narrow_pitch_branch["properties"]["target"]["maximum"], 8.0)
        self.assertEqual(
            narrow_schema["properties"]["stages"]["maxItems"],
            NARROW_TUNING.max_policy_stages,
        )

        payload = _policy_payload()
        payload["stages"][0]["controls"]["set_pitch_cmd"] = {
            "kind": "feedback",
            "state": "pitch_deg",
            "target": 5.0,
            "kp": 0.03,
            "min": -0.15,
            "max": 0.15,
            "slew_rate": 0.10,
        }
        self.assertEqual(parse_flight_policy(payload, WIDE_TUNING).tuning_id, WIDE_TUNING.tuning_id)
        with self.assertRaisesRegex(ValueError, "synthetic-narrow-v1 axis envelope"):
            parse_flight_policy(payload, NARROW_TUNING)

    def test_feedback_pairs_and_deadbands_are_tuning_specific(self):
        payload = _policy_payload()
        payload["stages"][0]["timeout_ticks"] = 100
        payload["stages"][0]["controls"]["set_pitch_cmd"] = {
            "kind": "feedback",
            "state": "pitch_deg",
            "target": 5.0,
            "kp": 0.01,
            "min": -0.08,
            "max": 0.08,
            "slew_rate": 0.04,
        }
        narrow = parse_flight_policy(payload, NARROW_TUNING)
        self.assertEqual(narrow.stages[0].controls["set_pitch_cmd"].deadband, 1.0)

        payload["stages"][0]["controls"]["set_pitch_cmd"].update(
            {"state": "airspeed_kts", "target": 75.0, "kp": -0.01}
        )
        self.assertEqual(parse_flight_policy(payload, WIDE_TUNING).tuning_id, WIDE_TUNING.tuning_id)
        with self.assertRaisesRegex(ValueError, "feedback pair.*not allowed"):
            parse_flight_policy(payload, NARROW_TUNING)

    def test_default_tuning_rejects_unlisted_feedback_pairs(self):
        payload = _policy_payload()
        payload["stages"][0]["controls"]["set_throttle"].update(
            {
                "state": "roll_deg",
                "target": 0.0,
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            r"feedback pair set_throttle <- roll_deg is not allowed",
        ):
            parse_flight_policy(payload)

    def test_default_tuning_accepts_arbitrary_targets_inside_profile_envelope(self):
        payload = _policy_payload()
        payload["stages"][0]["controls"]["set_throttle"]["target"] = 91.0
        payload["stages"][0]["until"]["conditions"][0]["value"] = 91.0

        plan = parse_flight_policy(payload)

        self.assertEqual(plan.stages[0].controls["set_throttle"].target, 91.0)
        self.assertEqual(plan.stages[0].conditions[0].value, 91.0)

    def test_default_tuning_rejects_targets_outside_profile_envelope(self):
        for target in (54.9, 155.1):
            payload = _policy_payload()
            payload["stages"][0]["controls"]["set_throttle"]["target"] = target
            with self.subTest(target=target), self.assertRaisesRegex(
                ValueError,
                "target outside tuning",
            ):
                parse_flight_policy(payload)

    def test_default_schema_exposes_only_whitelisted_feedback_states(self):
        schema = flight_policy_tool_schema()["function"]["parameters"]
        throttle = schema["properties"]["stages"]["items"]["properties"][
            "controls"
        ]["properties"]["set_throttle"]

        self.assertEqual(
            set(throttle["oneOf"][1]["properties"]["state"]["enum"]),
            {"airspeed_kts", "ground_speed_kts", "vertical_speed_fpm"},
        )

    def test_stage_limits_are_tuning_specific_in_schema_and_parser(self):
        schema = flight_policy_tool_schema(NARROW_TUNING)["function"]["parameters"]
        stage_schema = schema["properties"]["stages"]["items"]
        self.assertEqual(stage_schema["properties"]["timeout_ticks"]["maximum"], 100)

        payload = _policy_payload()
        payload["stages"][0]["timeout_ticks"] = 101
        with self.assertRaisesRegex(ValueError, r"outside \[1,100\]"):
            parse_flight_policy(payload, NARROW_TUNING)

    def test_feedback_rejects_deadband_outside_supported_range(self):
        for deadband in (-0.01, 10_000.01):
            payload = _policy_payload()
            payload["stages"][0]["controls"]["set_throttle"]["deadband"] = deadband

            with self.subTest(deadband=deadband), self.assertRaisesRegex(
                ValueError,
                "deadband outside",
            ):
                parse_flight_policy(payload)

    def test_airspeed_to_pitch_feedback_accepts_safe_bounded_p_control(self):
        payload = _policy_payload()
        payload["stages"][0]["controls"]["set_pitch_cmd"] = {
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

        plan = parse_flight_policy(payload)

        pitch_law = plan.stages[0].controls["set_pitch_cmd"]
        self.assertIsInstance(pitch_law, FeedbackLaw)
        self.assertEqual(pitch_law.kp, -0.01)
        self.assertEqual(pitch_law.slew_rate, 0.10)

    def test_airspeed_to_pitch_feedback_rejects_unsafe_parameters(self):
        safe_law = {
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
        unsafe_cases = (
            ({"kp": 0.01}, "kp outside tuning range"),
            ({"kp": -0.031}, "kp outside tuning range"),
            ({"ki": 0.001}, "ki outside tuning range"),
            ({"kd": 0.001}, "kd outside tuning range"),
            ({"min": -0.21}, "axis envelope"),
            ({"max": 0.21}, "axis envelope"),
            ({"slew_rate": 0.13}, "slew_rate must not exceed 0.12"),
        )
        for override, message in unsafe_cases:
            payload = _policy_payload()
            candidate_law = copy.deepcopy(safe_law)
            candidate_law.update(override)
            payload["stages"][0]["controls"]["set_pitch_cmd"] = candidate_law

            with self.subTest(override=override), self.assertRaisesRegex(ValueError, message):
                parse_flight_policy(payload)

    def test_until_stage_rejects_non_neutral_constant_primary_axis(self):
        payload = _policy_payload()
        payload["stages"][0]["controls"]["set_pitch_cmd"] = {
            "kind": "constant",
            "value": 0.01,
        }

        with self.assertRaisesRegex(ValueError, "must use feedback or neutral input"):
            parse_flight_policy(payload)

    def test_policy_rejects_missing_control_channel(self):
        payload = _policy_payload()
        del payload["stages"][0]["controls"]["set_roll_cmd"]

        with self.assertRaisesRegex(ValueError, "missing channels: set_roll_cmd"):
            parse_flight_policy(payload)

    def test_policy_rejects_missing_terminal_control_channel(self):
        payload = _policy_payload()
        del payload["on_complete"]["set_gear"]

        with self.assertRaisesRegex(ValueError, "missing control channels: set_gear"):
            parse_flight_policy(payload)

    def test_compact_v2_rejects_invalid_baseline(self):
        invalid_cases = (
            ([0.0] * 7, "must contain exactly 8 values"),
            ([0.21, 0.0, 0.0, 0.4, 0.0, 0.0, 1, 0], "axis envelope"),
            ([0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.5, 0], "must be 0 or 1"),
        )
        for baseline, message in invalid_cases:
            payload = _compact_policy_payload()
            payload["baseline"] = baseline

            with self.subTest(baseline=baseline), self.assertRaisesRegex(
                ValueError,
                message,
            ):
                parse_flight_policy(payload)

    def test_compact_v2_rejects_invalid_discrete_stage_override(self):
        payload = _compact_policy_payload()
        payload["stages"][0]["controls"]["set_gear"] = 0.5

        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            parse_flight_policy(payload)

    def test_compact_v2_rejects_unknown_stage_control(self):
        payload = _compact_policy_payload()
        payload["stages"][0]["controls"]["set_trim"] = 0.1

        with self.assertRaisesRegex(ValueError, "unknown channels: set_trim"):
            parse_flight_policy(payload)

    def test_compact_v2_terminal_vectors_reject_non_binary_discrete_values(self):
        cases = (
            ("on_complete", 6),
            ("on_complete", 7),
            ("on_timeout", 6),
            ("on_timeout", 7),
        )
        for terminal_field, index in cases:
            payload = _compact_policy_payload()
            payload["on_timeout"] = list(payload["on_complete"])
            payload[terminal_field][index] = 0.5

            with self.subTest(
                terminal_field=terminal_field,
                channel=CONTROL_CHANNELS[index],
            ), self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                parse_flight_policy(payload)

    def test_compact_v2_terminal_vectors_reject_out_of_range_continuous_values(self):
        cases = (
            ("on_complete", 0, 0.21),
            ("on_timeout", 3, 1.01),
        )
        for terminal_field, index, value in cases:
            payload = _compact_policy_payload()
            payload["on_timeout"] = list(payload["on_complete"])
            payload[terminal_field][index] = value

            with self.subTest(
                terminal_field=terminal_field,
                channel=CONTROL_CHANNELS[index],
            ), self.assertRaisesRegex(ValueError, "outside|out of range"):
                parse_flight_policy(payload)

    def test_policy_rejects_out_of_range_and_invalid_laws(self):
        cases = []

        out_of_range = _policy_payload()
        out_of_range["stages"][0]["controls"]["set_throttle"] = {
            "kind": "constant",
            "value": 1.01,
        }
        cases.append((out_of_range, "outside"))

        discrete_feedback = _policy_payload()
        discrete_feedback["stages"][0]["controls"]["set_gear"] = copy.deepcopy(
            discrete_feedback["stages"][0]["controls"]["set_throttle"]
        )
        cases.append((discrete_feedback, "cannot use feedback on a discrete channel"))

        invalid_state = _policy_payload()
        invalid_state["stages"][0]["controls"]["set_throttle"]["state"] = "unknown_state"
        cases.append((invalid_state, "state is not supported"))

        for payload, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                parse_flight_policy(payload)


class TestTimedControlProgram(unittest.TestCase):
    def test_timed_program_compiles_to_deterministic_sequence(self):
        start = _control_values(throttle=0.4)
        end = _control_values(throttle=1.0)
        program = {
            "schema_version": 1,
            "tick_hz": 10,
            "continue_after": False,
            "statements": [
                {"op": "hold_for", "duration_ticks": 10, "controls": start},
                {"op": "ramp_for", "duration_ticks": 10, "from": start, "to": end},
            ],
        }

        plan = compile_timed_control_program(program)
        vectors = decode_control_plan(plan)

        self.assertEqual(plan.duration_ticks, 20)
        self.assertFalse(plan.continue_after)
        self.assertEqual(len(plan.segments), 2)
        self.assertEqual(len(vectors), 20)
        self.assertTrue(all(len(vector) == 8 for vector in vectors))
        self.assertEqual(vectors[0], (0, 0, 0, 40, 0, 0, 1, 0))
        self.assertEqual(vectors[-1], (0, 0, 0, 100, 0, 0, 1, 0))

    def test_timed_program_rejects_missing_and_out_of_range_controls(self):
        missing = _control_values()
        del missing["parkbrake"]
        out_of_range = _control_values(throttle=1.5)

        for controls, message in (
            (missing, "missing control channels: parkbrake"),
            (out_of_range, "control value out of range: set_throttle"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compile_timed_control_program(
                        {
                            "schema_version": 1,
                            "tick_hz": 10,
                            "continue_after": False,
                            "statements": [
                                {
                                    "op": "hold_for",
                                    "duration_ticks": 10,
                                    "controls": controls,
                                }
                            ],
                        }
                    )


if __name__ == "__main__":
    unittest.main()
