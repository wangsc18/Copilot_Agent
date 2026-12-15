import json
import pathlib
import sys
import tempfile
import unittest
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    load_aircraft_profile,
)


class TestAircraftProfile(unittest.TestCase):
    def test_loads_repository_c172_profile(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        profile = load_aircraft_profile(root)
        self.assertEqual(profile.profile_id, "xp11-default-c172sp-v1")
        self.assertIn("cruise", profile.allowed_phases)
        self.assertEqual(
            profile.reactive_policy.to_dict(),
            DEFAULT_REACTIVE_POLICY_TUNING.to_dict(),
        )

    def test_reactive_tuning_mappings_are_immutable(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        tuning = load_aircraft_profile(root).reactive_policy

        with self.assertRaises(TypeError):
            tuning.axis_slew_limits_per_s["set_pitch_cmd"] = 1.0
        with self.assertRaises(TypeError):
            tuning.feedback_pair_gain_limits["set_pitch_cmd"]["pitch_deg"] = None

    def test_default_reactive_tuning_is_explicit_and_deny_by_default(self):
        tuning = DEFAULT_REACTIVE_POLICY_TUNING

        self.assertFalse(tuning.allow_unlisted_feedback_pairs)
        self.assertEqual(
            set(tuning.axis_output_limits),
            {
                "set_pitch_cmd",
                "set_roll_cmd",
                "set_rudder_cmd",
                "set_throttle",
                "set_speedbrake",
                "set_flaps",
            },
        )
        self.assertEqual(set(tuning.axis_slew_limits_per_s), set(tuning.axis_output_limits))
        self.assertEqual(set(tuning.axis_gain_limits), set(tuning.axis_output_limits))
        self.assertEqual(
            set(tuning.feedback_pair_gain_limits["set_throttle"]),
            {"airspeed_kts", "ground_speed_kts", "vertical_speed_fpm"},
        )
        self.assertEqual(
            set(tuning.target_limits_by_state),
            set(tuning.default_deadbands_by_state),
        )

    def test_deny_by_default_tuning_requires_limits_for_each_listed_pair(self):
        tuning = DEFAULT_REACTIVE_POLICY_TUNING
        target_limits = dict(tuning.target_limits_by_state)
        del target_limits["airspeed_kts"]

        with self.assertRaisesRegex(
            ValueError,
            "feedback states require target limits: airspeed_kts",
        ):
            replace(tuning, target_limits_by_state=target_limits)

        axis_gain_limits = dict(tuning.axis_gain_limits)
        del axis_gain_limits["set_throttle"]
        with self.assertRaisesRegex(
            ValueError,
            "gain=set_throttle",
        ):
            replace(tuning, axis_gain_limits=axis_gain_limits)

    def test_unknown_profile_does_not_fall_back_silently(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises(FileNotFoundError),
        ):
            load_aircraft_profile(pathlib.Path(directory), profile_id="missing-profile")

    def test_unknown_profile_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            profiles = root / "aircraft_profiles"
            profiles.mkdir()
            path = profiles / "custom.json"
            path.write_text(
                json.dumps({"profile_id": "custom", "typo_max_bank": 20}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown profile fields"):
                load_aircraft_profile(root, profile_id="custom")

    def test_unknown_nested_reactive_tuning_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            profiles = root / "aircraft_profiles"
            profiles.mkdir()
            (profiles / "custom.json").write_text(
                json.dumps(
                    {
                        "profile_id": "custom",
                        "reactive_policy": {"unknown_limit": 1},
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "reactive_policy has unknown fields"):
                load_aircraft_profile(root, profile_id="custom")

    def test_non_default_profile_cannot_inherit_c172_fields_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            profiles = root / "aircraft_profiles"
            profiles.mkdir()
            (profiles / "custom.json").write_text(
                json.dumps({"profile_id": "custom", "aircraft_name": "Custom"}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "requires explicit fields"):
                load_aircraft_profile(root, profile_id="custom")

    def test_profile_file_id_must_match_requested_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            profiles = root / "aircraft_profiles"
            profiles.mkdir()
            (profiles / "custom.json").write_text(
                json.dumps({"profile_id": "different"}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "does not match requested"):
                load_aircraft_profile(root, profile_id="custom")

    def test_complete_non_default_profile_loads_without_hidden_defaults(self):
        repository_root = pathlib.Path(__file__).resolve().parent.parent
        payload = load_aircraft_profile(repository_root).to_dict()
        payload["profile_id"] = "custom"
        payload["aircraft_name"] = "Explicit Custom Aircraft"
        payload["reactive_policy"]["tuning_id"] = "custom-reactive-v1"
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            profiles = root / "aircraft_profiles"
            profiles.mkdir()
            (profiles / "custom.json").write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            profile = load_aircraft_profile(root, profile_id="custom")

        self.assertEqual(profile.profile_id, "custom")
        self.assertEqual(profile.reactive_policy.tuning_id, "custom-reactive-v1")


if __name__ == "__main__":
    unittest.main()
