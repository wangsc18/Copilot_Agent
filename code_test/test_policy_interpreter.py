import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.policy_artifacts import PolicyCompiler
from agent_core.policy_interpreter import PolicyInterpreter
from code_test.fixtures import make_snapshot
from data_collection.policy_pipeline.verification import (
    verify_policy_on_recorded_states,
)


def _artifact(template_id, parameters):
    return {
        "schema_version": 1,
        "kind": "template",
        "template_id": template_id,
        "template_version": 1,
        "parameters": parameters,
    }


class TestPolicyInterpreter(unittest.TestCase):
    def test_teacher_forced_verifier_uses_runtime_default_initialization(self):
        wire = PolicyCompiler().compile_wire(
            _artifact("hold_wings_level", {"duration_s": 5.0})
        )
        snapshots = [
            make_snapshot(timestamp_s=100.0 + index * 0.1, roll_deg=10.0)
            for index in range(5)
        ]
        reference = [(0, 100, 0, 0, 0, 0, 1, 0)] * len(snapshots)

        result = verify_policy_on_recorded_states(wire, snapshots, reference)

        self.assertEqual(result.predicted_vectors[0][1], -2)
        self.assertEqual(result.diagnostics["initialization"], "runtime_default")

    def test_seeded_output_matches_online_bumpless_replacement_first_tick(self):
        plan = PolicyCompiler().compile(
            _artifact("hold_wings_level", {"duration_s": 5.0})
        )
        snapshot = make_snapshot(timestamp_s=100.0, roll_deg=10.0)

        unseeded = PolicyInterpreter(plan).step(snapshot)
        seeded = PolicyInterpreter(
            plan,
            initial_outputs={"set_roll_cmd": 0.10},
        ).step(snapshot)

        self.assertEqual(unseeded.vector[1], -2)
        self.assertEqual(seeded.vector[1], 8)

    def test_reset_restores_initial_output_seed(self):
        plan = PolicyCompiler().compile(
            _artifact("hold_wings_level", {"duration_s": 5.0})
        )
        interpreter = PolicyInterpreter(
            plan,
            initial_outputs={"set_roll_cmd": 0.10},
        )
        snapshot = make_snapshot(timestamp_s=100.0, roll_deg=10.0)
        first = interpreter.step(snapshot)
        snapshot.timestamp_s += 0.1
        interpreter.step(snapshot)

        interpreter.reset()
        snapshot.timestamp_s = 100.0
        after_reset = interpreter.step(snapshot)

        self.assertEqual(first.vector, after_reset.vector)

    def test_feedback_uses_deadband_slew_and_control_quantization(self):
        plan = PolicyCompiler().compile(
            _artifact("accelerate_to_airspeed", {"target_airspeed_kts": 75.0})
        )
        interpreter = PolicyInterpreter(plan)
        snapshot = make_snapshot(
            timestamp_s=100.0,
            airspeed_kts=65.0,
            roll_deg=10.0,
            throttle_cmd=0.40,
            throttle_used_ratio=0.40,
        )

        frame = interpreter.step(snapshot)

        self.assertEqual(frame.status, "running")
        self.assertEqual(frame.vector[1], -2)
        self.assertEqual(frame.vector[3], 43)
        self.assertEqual(frame.feedback["set_roll_cmd"]["error"], -9.75)
        self.assertEqual(frame.feedback["set_throttle"]["error"], 9.0)

    def test_duplicate_snapshot_holds_feedback_outputs(self):
        plan = PolicyCompiler().compile(
            _artifact("hold_airspeed", {"target_airspeed_kts": 95.0, "duration_s": 5.0})
        )
        interpreter = PolicyInterpreter(plan)
        snapshot = make_snapshot(
            timestamp_s=100.0,
            airspeed_kts=85.0,
            throttle_cmd=0.40,
            throttle_used_ratio=0.40,
        )

        first = interpreter.step(snapshot)
        repeated = interpreter.step(snapshot)

        self.assertEqual(first.vector[3], repeated.vector[3])
        self.assertTrue(repeated.feedback["set_throttle"]["held_previous_output"])
        self.assertFalse(repeated.feedback["set_throttle"]["new_snapshot"])

    def test_condition_requires_stable_elapsed_time(self):
        plan = PolicyCompiler().compile(
            _artifact("accelerate_to_airspeed", {"target_airspeed_kts": 75.0})
        )
        interpreter = PolicyInterpreter(plan)
        snapshot = make_snapshot(timestamp_s=100.0, airspeed_kts=75.0)

        frames = []
        for index in range(5):
            snapshot.timestamp_s = 100.0 + index * 0.1
            frames.append(interpreter.step(snapshot))

        self.assertTrue(all(frame.status == "running" for frame in frames[:4]))
        self.assertEqual(frames[4].status, "completed")
        self.assertEqual(frames[4].reason, "policy_completed")

    def test_duration_stage_runs_exact_number_of_ticks(self):
        plan = PolicyCompiler().compile(
            _artifact("hold_wings_level", {"duration_s": 0.2})
        )
        interpreter = PolicyInterpreter(plan)
        snapshot = make_snapshot(timestamp_s=100.0, roll_deg=4.0)

        first = interpreter.step(snapshot)
        snapshot.timestamp_s += 0.1
        second = interpreter.step(snapshot)
        snapshot.timestamp_s += 0.1
        terminal = interpreter.step(snapshot)

        self.assertEqual(first.status, "running")
        self.assertEqual(second.status, "running")
        self.assertEqual(terminal.status, "completed")

    def test_circular_heading_error_uses_shortest_direction(self):
        plan = PolicyCompiler().compile(
            _artifact("track_heading", {"target_heading_deg": 2.0})
        )
        interpreter = PolicyInterpreter(plan)
        snapshot = make_snapshot(timestamp_s=100.0, heading_true_deg=358.0)

        frame = interpreter.step(snapshot)

        self.assertEqual(frame.feedback["set_roll_cmd"]["raw_error"], 4.0)
        self.assertGreater(frame.vector[1], 0)

    def test_regressed_timestamp_fails_deterministically(self):
        plan = PolicyCompiler().compile(
            _artifact("hold_wings_level", {"duration_s": 5.0})
        )
        interpreter = PolicyInterpreter(plan)
        snapshot = make_snapshot(timestamp_s=100.0)
        interpreter.step(snapshot)
        snapshot.timestamp_s = 99.0

        frame = interpreter.step(snapshot)

        self.assertEqual(frame.status, "failed")
        self.assertEqual(frame.reason, "state_timestamp_regressed")
        self.assertTrue(frame.terminal)

    def test_reset_replays_the_same_trace_deterministically(self):
        plan = PolicyCompiler().compile(
            _artifact("hold_wings_level", {"duration_s": 0.2})
        )
        interpreter = PolicyInterpreter(plan)

        def trace():
            return [
                make_snapshot(timestamp_s=100.0, roll_deg=5.0),
                make_snapshot(timestamp_s=100.1, roll_deg=4.0),
                make_snapshot(timestamp_s=100.2, roll_deg=3.0),
            ]

        first = [frame.to_dict() for frame in interpreter.replay(trace())]
        interpreter.reset()
        second = [frame.to_dict() for frame in interpreter.replay(trace())]

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
