import json
import pathlib
import sys
import unittest
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_core import FlightSnapshot
from data_collection.build_control_sequence_sft import build_conversation
from data_collection.segment_events import CONTROL_CHANNELS, _build_control_metadata, _make_event


def snapshot(timestamp_s: float, altitude_ft: float) -> dict:
    return asdict(
        FlightSnapshot(
            timestamp_s=timestamp_s, altitude_ft=altitude_ft, altitude_msl_m=altitude_ft / 3.28084,
            airspeed_kts=90.0, ground_speed_kts=85.0, vertical_speed_fpm=100.0,
            pitch_deg=2.0, roll_deg=0.0, heading_true_deg=90.0, gear_ratio=1.0,
            throttle_cmd=0.5, throttle_used_ratio=0.5, flaps_ratio=0.0,
            speedbrake_ratio=0.0, park_brake_ratio=0.0, left_brake_ratio=0.0,
            right_brake_ratio=0.0,
        )
    )


def control(t_ms: int, pitch: float = 0.1) -> dict:
    return {
        "t_ms": t_ms,
        "controls": {
            "set_pitch_cmd": pitch, "set_roll_cmd": 0.0, "set_rudder_cmd": 0.0,
            "set_throttle": 0.5, "set_speedbrake": 0.0, "set_flaps": 0.0,
            "set_gear": 1, "parkbrake": 0,
        },
    }


class TestControlSequenceData(unittest.TestCase):
    def test_control_metadata_requires_complete_command_semantics(self):
        manifest = {
            "control_schema_version": 2,
            "control_sample_hz": 10,
            "control_semantics": "commanded_controls",
            "control_count": 8,
            "control_datarefs": {name: f"sim/test/{name}" for name in CONTROL_CHANNELS},
        }
        self.assertEqual(_build_control_metadata(manifest, {})["quality"], "verified_command_semantics")
        manifest["control_count"] = 7
        metadata = _build_control_metadata(manifest, {})
        self.assertEqual(metadata["quality"], "unverified_control_semantics")
        self.assertIn("control_count_not_8", metadata["quality_issues"])

    def test_segment_includes_controls_and_ten_second_preroll(self):
        states = [{"t_ms": t, "snapshot": snapshot(t / 1000.0, 1000 + t / 1000.0)} for t in range(0, 21000, 500)]
        controls = [control(t) for t in range(10000, 20000, 100)]
        event = _make_event(
            "s1", "engine_failure", 10000, 20000, states, controls, [],
            score=5, control_metadata={"quality": "verified_command_semantics"},
        )
        self.assertEqual(event["state_trajectory"][0]["t_ms"], 0)
        self.assertEqual(len(event["control_trajectory"]), 100)
        self.assertTrue(all(10000 <= item["t_ms"] < 20000 for item in event["control_trajectory"]))

    def test_builds_causal_multi_turn_conversation(self):
        t0 = 10000
        t1 = 21000
        states = [
            {"t_ms": t, "snapshot": snapshot(t / 1000.0, 1000 + t / 1000.0)}
            for t in range(0, t1 + 1, 500)
        ]
        controls = [control(t, pitch=0.1 if t < 15000 else 0.2) for t in range(t0, t1, 100)]
        event = {
            "event_id": "e1", "session_id": "s1", "event_type": "engine_failure",
            "t_start_ms": t0, "t_end_ms": t1, "state_trajectory": states,
            "control_trajectory": controls, "instructor_score": 5,
            "dialogue": [
                {"t_ms": 9500, "role": "pilot", "text": "hold heading 270", "is_final": True},
                {"t_ms": 10500, "role": "pilot", "text": "future correction", "is_final": True},
            ],
            "control_metadata": {
                "quality": "verified_command_semantics",
                "session_context": {"mission_brief": "training flight", "event_type_observable": False},
            },
        }
        sample = build_conversation(event)
        self.assertIsNotNone(sample)
        self.assertEqual(sample["schema_version"], 5)
        first_window = sample["metadata"]["windows"][0]
        self.assertEqual(first_window["maximum_reconstruction_error"]["set_gear"], 0)
        self.assertEqual(first_window["ramp_channel_tolerances"]["set_pitch_cmd"], 2)
        messages = sample["messages"]
        self.assertEqual([item["role"] for item in messages], ["system", "user", "assistant", "user", "assistant", "user", "assistant"])
        first_input = json.loads(messages[1]["content"])
        second_input = json.loads(messages[3]["content"])
        self.assertLessEqual(first_input["state_context"]["summary"]["current"]["timestamp_s"], 10.0)
        self.assertLessEqual(second_input["state_context"]["summary"]["current"]["timestamp_s"], 15.0)
        self.assertNotIn("latest", first_input["state_context"])
        self.assertNotIn("observable_event_type", first_input["task"])
        self.assertEqual(first_input["task"]["task_text"], "hold heading 270")
        self.assertEqual(second_input["task"]["task_text"], "future correction")
        first_plan = json.loads(messages[2]["content"])["arguments"]
        self.assertEqual(first_plan["duration_ticks"], 50)
        self.assertTrue(first_plan["continue_after"])
        final_plan = json.loads(messages[-1]["content"])["arguments"]
        self.assertFalse(final_plan["continue_after"])
        self.assertEqual(final_plan["duration_ticks"], 10)

    def test_legacy_control_semantics_are_excluded_by_default(self):
        event = {"control_metadata": {"quality": "legacy_mixed_control_semantics"}}
        self.assertIsNone(build_conversation(event))


if __name__ == "__main__":
    unittest.main()
