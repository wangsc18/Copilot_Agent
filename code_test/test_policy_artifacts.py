import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.flight_policy import FeedbackLaw
from agent_core.policy_artifacts import (
    DEFAULT_TEMPLATE_REGISTRY_PATH,
    POLICY_COMPILER_VERSION,
    InlinePolicyArtifact,
    NoActionPolicyArtifact,
    PolicyCompiler,
    PolicyTemplateRegistry,
    TemplatePolicyArtifact,
    canonical_compact_policy,
    parse_policy_artifact,
    serialize_compact_policy,
)

VALID_TEMPLATE_PARAMETERS = {
    "accelerate_to_airspeed": {"target_airspeed_kts": 75.0},
    "climb_to_altitude_at_airspeed": {
        "target_altitude_ft": 3500.0,
        "target_airspeed_kts": 74.0,
    },
    "descend_to_altitude_at_airspeed": {
        "target_altitude_ft": 1500.0,
        "target_airspeed_kts": 95.0,
    },
    "level_off": {"target_airspeed_kts": 95.0},
    "hold_vertical_speed": {
        "target_vertical_speed_fpm": 500.0,
        "target_airspeed_kts": 74.0,
        "duration_s": 8.0,
    },
    "hold_wings_level": {"duration_s": 8.0},
    "track_heading": {"target_heading_deg": 270.0},
    "hold_airspeed": {"target_airspeed_kts": 95.0, "duration_s": 8.0},
}


def _template_artifact(template_id, parameters):
    return {
        "schema_version": 1,
        "kind": "template",
        "template_id": template_id,
        "template_version": 1,
        "parameters": parameters,
    }


def _inline_policy():
    return {
        "schema_version": 2,
        "tick_hz": 10,
        "name": "inline_hold",
        "baseline": [0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 1, 0],
        "stages": [
            {
                "name": "hold",
                "controls": {
                    "set_roll_cmd": {
                        "kind": "feedback",
                        "state": "roll_deg",
                        "target": 0.0,
                        "kp": 0.025,
                        "min": -0.2,
                        "max": 0.2,
                    }
                },
                "duration_ticks": 20,
            }
        ],
        "on_complete": [0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 1, 0],
    }


class TestPolicyArtifacts(unittest.TestCase):
    def test_compiler_version_is_stable_for_dataset_provenance(self):
        self.assertEqual(POLICY_COMPILER_VERSION, "policy-compiler-v1")

    def test_registry_contains_exactly_the_initial_control_primitives(self):
        registry = PolicyTemplateRegistry.load(DEFAULT_TEMPLATE_REGISTRY_PATH)

        self.assertEqual(set(registry.template_ids), set(VALID_TEMPLATE_PARAMETERS))

    def test_registry_explicitly_limits_default_tuning_to_c172(self):
        registry = PolicyTemplateRegistry.load(DEFAULT_TEMPLATE_REGISTRY_PATH)

        self.assertEqual(
            registry.compatible_aircraft_icaos("xp11-default-c172sp-reactive-v1"),
            ("C172",),
        )
        self.assertTrue(
            registry.supports_aircraft("xp11-default-c172sp-reactive-v1", "c172")
        )
        self.assertFalse(
            registry.supports_aircraft("xp11-default-c172sp-reactive-v1", "B738")
        )
        self.assertFalse(
            registry.supports_aircraft("xp11-default-c172sp-reactive-v1", None)
        )
        self.assertFalse(registry.supports_aircraft("unknown-tuning", "C172"))

    def test_registry_rejects_compatibility_for_unknown_calibration(self):
        raw = json.loads(DEFAULT_TEMPLATE_REGISTRY_PATH.read_text(encoding="utf-8"))
        raw["tuning_compatibility"]["unknown-tuning"] = {
            "aircraft_icao": ["C172"]
        }

        with self.assertRaisesRegex(ValueError, "unknown calibration"):
            PolicyTemplateRegistry(raw)

    def test_registry_without_compatibility_loads_but_fails_closed(self):
        raw = json.loads(DEFAULT_TEMPLATE_REGISTRY_PATH.read_text(encoding="utf-8"))
        raw.pop("tuning_compatibility")

        registry = PolicyTemplateRegistry(raw)

        self.assertFalse(
            registry.supports_aircraft("xp11-default-c172sp-reactive-v1", "C172")
        )

    def test_all_templates_compile_to_valid_compact_v2(self):
        compiler = PolicyCompiler()

        for template_id, parameters in VALID_TEMPLATE_PARAMETERS.items():
            with self.subTest(template_id=template_id):
                wire = compiler.compile_wire(_template_artifact(template_id, parameters))
                plan = compiler.compile(_template_artifact(template_id, parameters))

                self.assertIsNotNone(wire)
                self.assertEqual(wire["schema_version"], 2)
                self.assertEqual(len(wire["baseline"]), 8)
                self.assertNotIn("plan_id", wire)
                self.assertIsNotNone(plan)
                self.assertEqual(plan.name, template_id)

    def test_template_artifact_contains_slots_but_not_controller_calibration(self):
        artifact = parse_policy_artifact(
            _template_artifact(
                "climb_to_altitude_at_airspeed",
                {"target_altitude_ft": 1500.0, "target_airspeed_kts": 74.0},
            )
        )
        self.assertIsInstance(artifact, TemplatePolicyArtifact)
        self.assertEqual(set(artifact.parameters), {"target_altitude_ft", "target_airspeed_kts"})

        plan = PolicyCompiler().compile(artifact)
        self.assertIsInstance(plan.stages[0].controls["set_pitch_cmd"], FeedbackLaw)

    def test_context_baseline_preserves_channels_not_owned_by_template(self):
        compiler = PolicyCompiler()
        baseline = {
            "set_pitch_cmd": 0.0,
            "set_roll_cmd": 0.0,
            "set_rudder_cmd": 0.0,
            "set_throttle": 0.22,
            "set_speedbrake": 0.30,
            "set_flaps": 0.40,
            "set_gear": 0,
            "parkbrake": 1,
        }

        wire = compiler.compile_wire(
            _template_artifact("hold_wings_level", {"duration_s": 5.0}),
            baseline_controls=baseline,
        )

        self.assertEqual(
            wire["baseline"],
            [0.0, 0.0, 0.0, 0.22, 0.30, 0.40, 0, 1],
        )
        self.assertEqual(set(wire["stages"][0]["controls"]), {"set_roll_cmd"})
        self.assertEqual(
            wire["on_complete"],
            [0.0, 0.0, 0.0, 0.22, 0.30, 0.40, 0, 1],
        )
        self.assertEqual(
            wire["on_timeout"],
            [0.0, 0.0, 0.0, 0.22, 0.30, 0.40, 0, 1],
        )

    def test_climb_owns_explicit_throttle_but_preserves_configuration(self):
        compiler = PolicyCompiler()
        baseline = [0.0, 0.0, 0.0, 0.22, 0.30, 0.40, 0, 0]

        wire = compiler.compile_wire(
            _template_artifact(
                "climb_to_altitude_at_airspeed",
                {"target_altitude_ft": 3500.0, "target_airspeed_kts": 74.0},
            ),
            baseline_controls=baseline,
        )

        self.assertEqual(wire["baseline"], baseline)
        self.assertEqual(wire["stages"][0]["controls"]["set_throttle"], 0.85)
        self.assertEqual(wire["on_complete"][3], 0.55)
        self.assertEqual(wire["on_complete"][4:7], [0.30, 0.40, 0])

    def test_context_baseline_does_not_change_calibrated_feedback_bias(self):
        plan = PolicyCompiler().compile(
            _template_artifact("hold_wings_level", {"duration_s": 5.0}),
            baseline_controls=[0.0, 0.10, 0.0, 0.22, 0.0, 0.0, 1, 0],
        )

        roll_law = plan.stages[0].controls["set_roll_cmd"]
        self.assertIsInstance(roll_law, FeedbackLaw)
        self.assertEqual(roll_law.bias, 0.0)

    def test_no_baseline_argument_retains_original_template_defaults(self):
        wire = PolicyCompiler().compile_wire(
            _template_artifact(
                "climb_to_altitude_at_airspeed",
                {"target_altitude_ft": 3500.0, "target_airspeed_kts": 74.0},
            )
        )

        self.assertEqual(wire["baseline"][3], 0.85)
        self.assertNotIn("set_throttle", wire["stages"][0]["controls"])

    def test_no_action_compiles_to_no_runtime_policy(self):
        artifact = parse_policy_artifact(
            {"schema_version": 1, "kind": "no_action", "reason": "keep active policy"}
        )

        self.assertIsInstance(artifact, NoActionPolicyArtifact)
        self.assertIsNone(PolicyCompiler().compile_wire(artifact))
        self.assertIsNone(PolicyCompiler().compile(artifact))

    def test_inline_policy_is_canonicalized_and_validated(self):
        artifact = parse_policy_artifact(
            {"schema_version": 1, "kind": "inline", "policy": _inline_policy()}
        )
        wire = PolicyCompiler().compile_wire(artifact)

        self.assertIsInstance(artifact, InlinePolicyArtifact)
        self.assertEqual(wire["schema_version"], 2)
        self.assertIn("on_timeout", wire)
        self.assertNotIn("plan_id", wire)

    def test_compact_serializer_has_stable_keys_and_no_runtime_id(self):
        compiler = PolicyCompiler()
        plan = compiler.compile(
            _template_artifact("hold_airspeed", VALID_TEMPLATE_PARAMETERS["hold_airspeed"])
        )

        first = serialize_compact_policy(plan)
        second = serialize_compact_policy(json.loads(first))

        self.assertEqual(first, second)
        self.assertNotIn("plan_id", first)
        self.assertEqual(json.loads(first), canonical_compact_policy(plan))

    def test_template_parameters_are_strict_and_bounded(self):
        compiler = PolicyCompiler()
        with self.assertRaisesRegex(ValueError, "missing parameters: duration_s"):
            compiler.compile_wire(
                _template_artifact("hold_airspeed", {"target_airspeed_kts": 90.0})
            )
        with self.assertRaisesRegex(ValueError, "unknown parameters: kp"):
            compiler.compile_wire(
                _template_artifact(
                    "hold_airspeed",
                    {"target_airspeed_kts": 90.0, "duration_s": 5.0, "kp": 1.0},
                )
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            compiler.compile_wire(
                _template_artifact(
                    "hold_airspeed",
                    {"target_airspeed_kts": 500.0, "duration_s": 5.0},
                )
            )

    def test_unknown_artifact_fields_are_rejected(self):
        raw = _template_artifact("hold_wings_level", {"duration_s": 5.0})
        raw["kp"] = 0.5

        with self.assertRaisesRegex(ValueError, "unknown template artifact fields"):
            parse_policy_artifact(raw)

    def test_context_baseline_mapping_requires_all_canonical_channels(self):
        with self.assertRaisesRegex(ValueError, "missing channels"):
            PolicyCompiler().compile_wire(
                _template_artifact("hold_wings_level", {"duration_s": 5.0}),
                baseline_controls={"set_roll_cmd": 0.0},
            )


if __name__ == "__main__":
    unittest.main()
