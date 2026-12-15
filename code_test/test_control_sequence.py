import pathlib
import random
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.control_sequence import (
    ControlSequencePlan,
    HoldSegment,
    RampSegment,
    SamplesSegment,
    RAMP_CHANNEL_TOLERANCES,
    control_sequence_max_errors,
    control_sequences_within_codec_tolerance,
    decode_control_plan,
    encode_control_records,
    encode_control_vectors,
    parse_control_plan,
    quantize_controls,
)


ZERO = (0, 0, 0, 0, 0, 0, 1, 0)


class TestControlSequenceCodec(unittest.TestCase):
    def test_quantizes_all_channels(self):
        vector = quantize_controls(
            {
                "set_pitch_cmd": 0.125,
                "set_roll_cmd": -0.125,
                "set_rudder_cmd": 0.0,
                "set_throttle": 0.755,
                "set_speedbrake": -0.5,
                "set_flaps": 0.205,
                "set_gear": 0.7,
                "parkbrake": 0.2,
            }
        )
        self.assertEqual(vector, (13, -13, 0, 76, -50, 21, 1, 0))

    def test_canonical_codec_uses_hold_ramp_and_samples(self):
        values = [ZERO] * 3
        values += [(i, 0, 0, 0, 0, 0, 1, 0) for i in range(5)]
        values += [(30, -25, 0, 0, 0, 0, 1, 0), (-20, 35, 0, 0, 0, 0, 1, 0)]
        values += [values[-1]] * 40
        plan = encode_control_vectors(values)
        self.assertTrue(any(isinstance(item, HoldSegment) for item in plan.segments))
        self.assertTrue(any(isinstance(item, RampSegment) for item in plan.segments))
        self.assertTrue(any(isinstance(item, SamplesSegment) for item in plan.segments))
        self.assertTrue(control_sequences_within_codec_tolerance(values, decode_control_plan(plan)))

    def test_random_reconstruction_stays_within_codec_tolerance(self):
        rng = random.Random(9137)
        for _ in range(20):
            values = [
                (
                    rng.randint(-100, 100),
                    rng.randint(-100, 100),
                    rng.randint(-100, 100),
                    rng.randint(0, 100),
                    rng.randint(-50, 150),
                    rng.randint(0, 100),
                    rng.randint(0, 1),
                    rng.randint(0, 1),
                )
                for _ in range(50)
            ]
            decoded = decode_control_plan(encode_control_vectors(values))
            errors = control_sequence_max_errors(values, decoded)
            self.assertTrue(
                all(error <= tolerance for error, tolerance in zip(errors, RAMP_CHANNEL_TOLERANCES))
            )

    def test_near_linear_analog_sequence_uses_ramp_with_bounded_error(self):
        values = []
        noise = (0, 1, -2, 2, -1, 0, 1, -1, 2, 0)
        for tick in range(10):
            base = tick * 5
            values.append((base + noise[tick], 0, 0, 50, 0, 0, 1, 0))
        values += [values[-1]] * 40

        plan = encode_control_vectors(values)
        self.assertTrue(any(isinstance(item, RampSegment) for item in plan.segments))
        decoded = decode_control_plan(plan)
        self.assertTrue(control_sequences_within_codec_tolerance(values, decoded))
        self.assertNotEqual(decoded, values)

    def test_discrete_channels_must_match_exactly_for_ramp(self):
        values = [(tick, 0, 0, 50, 0, 0, int(tick == 5), 0) for tick in range(10)]
        values += [values[-1]] * 40

        plan = encode_control_vectors(values)
        decoded = decode_control_plan(plan)
        self.assertEqual([item[6:] for item in decoded], [item[6:] for item in values])

    def test_parser_rejects_unknown_fields_and_bad_lengths(self):
        with self.assertRaises(ValueError):
            parse_control_plan({"schema_version": 1, "tick_hz": 10, "duration_ticks": 50, "continue_after": True, "segments": [], "extra": 1})
        with self.assertRaises(ValueError):
            ControlSequencePlan((HoldSegment(2, ZERO),), 50)
            parse_control_plan({"schema_version": 1, "tick_hz": 10, "duration_ticks": 50, "continue_after": True, "segments": [{"kind": "hold", "ticks": 2, "u": list(ZERO)}]})

    def test_parser_rejects_coerced_scalar_types(self):
        payload = encode_control_vectors([ZERO] * 50).to_dict(include_runtime_id=False)
        payload["duration_ticks"] = 50.0
        with self.assertRaisesRegex(ValueError, "duration_ticks must be an integer"):
            parse_control_plan(payload)
        payload["duration_ticks"] = 50
        payload["continue_after"] = "false"
        with self.assertRaisesRegex(ValueError, "continue_after must be a boolean"):
            parse_control_plan(payload)

    def test_record_encoder_uses_controls_object(self):
        record = {
            "controls": {
                "set_pitch_cmd": 0.0,
                "set_roll_cmd": 0.0,
                "set_rudder_cmd": 0.0,
                "set_throttle": 0.5,
                "set_speedbrake": 0.0,
                "set_flaps": 0.0,
                "set_gear": 1,
                "parkbrake": 0,
            }
        }
        plan = encode_control_records([record] * 50)
        self.assertEqual(len(decode_control_plan(plan)), 50)


if __name__ == "__main__":
    unittest.main()
