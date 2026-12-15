from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data_collection.policy_pipeline import (
    SessionLoadError,
    build_policy_grid,
    evaluate_session_quality,
    load_canonical_session,
)


class PolicyPipelineSessionTest(unittest.TestCase):
    def _write_session(self, root: Path, *, mode: str = "formal", with_gap: bool = False) -> None:
        channel_defs = (
            (0, "pitch_input", "continuous", -1.0, 1.0),
            (1, "roll_input", "continuous", -1.0, 1.0),
            (2, "rudder_input", "continuous", -1.0, 1.0),
            (3, "throttle_1", "continuous", 0.0, 1.0),
            (4, "speedbrake_handle", "latched", -0.5, 1.5),
            (5, "flap_handle", "latched", 0.0, 1.0),
            (6, "gear_handle", "latched", 0.0, 1.0),
            (7, "parking_brake", "latched", 0.0, 1.0),
        )
        control_channels = [
            {
                "index": index,
                "name": name,
                "kind": kind,
                "selected_source": name,
                "raw": {"min": minimum, "max": maximum},
                "normalization": {
                    "output_min": minimum,
                    "output_max": maximum,
                    "invert": False,
                },
            }
            for index, name, kind, minimum, maximum in reversed(channel_defs)
        ]
        state_names = [
            ("pitch_deg", True),
            ("roll_deg", True),
            ("heading_deg", True),
            ("airspeed_kts", True),
            ("ground_speed_mps", True),
            ("vertical_speed_fpm", True),
            ("altitude_ft", True),
            ("sim_paused", False),
            ("sim_in_replay", False),
        ]
        manifest = {
            "schema_version": 1,
            "plugin": {"name": "Co-Pilot Adaptive Data Collector", "version": "test"},
            "session_id": "test-session",
            "complete": True,
            "mode": mode,
            "profile": {"profile_id": "test-c172", "status": "approved" if mode == "formal" else "draft"},
            "aircraft": {"icao": "C172"},
            "site": {"site_id": "school-a"},
            "sampling": {"control_hz": 20, "state_hz": 10, "max_gap_periods": 3},
            "control_semantics": "profile_ordered_raw_inputs",
            "state_semantics": "profile_ordered_numeric_with_validity_mask",
            "control_vector_length": len(control_channels),
            "state_vector_length": len(state_names),
            "control_channels": control_channels,
            "state_channels": [
                {
                    "index": index,
                    "name": name,
                    "required": required,
                    "selected_source": name,
                }
                for index, (name, required) in enumerate(state_names)
            ],
        }
        summary = {
            "complete": True,
            "collection_valid": True,
            "formal_training_candidate": mode == "formal",
            "quality_reasons": [],
        }
        setup = {"task_text": "Normal takeoff", "training_subject_id": "takeoff"}
        times = [0, 50_000, 100_000, 150_000, 200_000, 250_000]
        if with_gap:
            times = [0, 400_000]
        controls = [
            {
                "seq": index,
                "elapsed_us": elapsed,
                "t_ms": 1_000 + elapsed // 1_000,
                "u": [
                    index * 0.1,
                    0.2,
                    0.0,
                    min(1.0, 0.4 + index * 0.1),
                    0.0,
                    float(index % 2),
                    1.0,
                    0.0,
                ],
            }
            for index, elapsed in enumerate(times)
        ]
        state_times = [0, 150_000, 250_000] if not with_gap else [0, 400_000]
        states = []
        for index, elapsed in enumerate(state_times):
            paused = 1.0 if with_gap and index == 0 else 0.0
            replay = 1.0 if with_gap and index == 0 else 0.0
            states.append(
                {
                    "seq": index,
                    "elapsed_us": elapsed,
                    "t_ms": 1_000 + elapsed // 1_000,
                    "x": [
                        2.0 + index,
                        1.0,
                        90.0,
                        70.0,
                        10.0,
                        300.0,
                        1_000.0 + 100.0 * index,
                        paused,
                        replay,
                    ],
                    "valid": [True] * len(state_names),
                }
            )
        marks = [
            {"kind": "session_start", "elapsed_us": 0},
            {"kind": "event_start", "elapsed_us": 100_000, "event_type_id": "engine_failure"},
            {"kind": "session_end", "elapsed_us": times[-1]},
        ]
        root.mkdir(parents=True)
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (root / "session_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (root / "session_setup_snapshot.json").write_text(json.dumps(setup), encoding="utf-8")
        for name, rows in (
            ("controls.jsonl", controls),
            ("states.jsonl", states),
            ("instructor_marks.jsonl", marks),
        ):
            (root / name).write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
        (root / "transcript.jsonl").write_text(
            json.dumps({"elapsed_us": 80_000, "speaker": "instructor", "text": "Rotate"}) + "\n",
            encoding="utf-8",
        )
        sidecar = root / ".copilot-annotations" / "project-one"
        sidecar.mkdir(parents=True)
        (sidecar / "annotations.json").write_text(
            json.dumps({"schema_version": "1.2", "annotations": [{"label": "stable"}]}),
            encoding="utf-8",
        )

    def test_loads_manifest_order_aliases_and_optional_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "session"
            self._write_session(root)
            session = load_canonical_session(root)

        self.assertEqual(
            session.control_names,
            (
                "set_pitch_cmd",
                "set_roll_cmd",
                "set_rudder_cmd",
                "set_throttle",
                "set_speedbrake",
                "set_flaps",
                "set_gear",
                "parkbrake",
            ),
        )
        self.assertEqual(session.state_names[2], "heading_true_deg")
        self.assertEqual(session.state_names[4], "ground_speed_kts")
        self.assertAlmostEqual(session.states[0].values[4], 19.438444924406)
        self.assertEqual(session.setup["task_text"], "Normal takeoff")
        self.assertEqual(session.metadata["aircraft"]["icao"], "C172")
        self.assertEqual(session.instructor_marks[1]["kind"], "event_start")
        self.assertEqual(session.transcript[0]["text"], "Rotate")
        self.assertEqual(session.annotations[0]["annotations"][0]["label"], "stable")

    def test_policy_grid_uses_future_control_interval_but_only_past_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "session"
            self._write_session(root)
            grid = build_policy_grid(load_canonical_session(root))

        np.testing.assert_array_equal(grid.elapsed_us, np.asarray([0, 100_000]))
        self.assertAlmostEqual(grid.controls[0, 0], 0.05)
        self.assertAlmostEqual(grid.controls[1, 0], 0.25)
        self.assertAlmostEqual(grid.controls[1, 3], 0.65)
        self.assertEqual(grid.controls[1, 5], 1.0)
        self.assertEqual(grid.states[1, 0], 2.0)
        snapshot = grid.flight_snapshot_at(1)
        self.assertEqual(snapshot.timestamp_s, 0.1)
        self.assertEqual(snapshot.heading_true_deg, 90.0)
        self.assertAlmostEqual(snapshot.ground_speed_kts, 19.438444924406)
        self.assertAlmostEqual(snapshot.throttle_cmd, 0.65)

    def test_quality_accepts_formal_and_rejects_survey_gap_pause_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            formal_root = Path(temp) / "formal"
            self._write_session(formal_root)
            formal = evaluate_session_quality(
                load_canonical_session(formal_root), verify_checksums=False
            )
            survey_root = Path(temp) / "survey"
            self._write_session(survey_root, mode="survey", with_gap=True)
            survey = evaluate_session_quality(
                load_canonical_session(survey_root), verify_checksums=False
            )

        self.assertTrue(formal.trainable)
        self.assertFalse(survey.trainable)
        codes = {issue.code for issue in survey.issues}
        self.assertIn("survey_not_trainable", codes)
        self.assertIn("profile_not_approved", codes)
        self.assertIn("isolated_sampling_gap", codes)
        self.assertIn("paused_samples", codes)
        self.assertIn("replay_samples", codes)

    def test_rejects_vector_length_not_matching_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "session"
            self._write_session(root)
            path = root / "controls.jsonl"
            row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            row["u"].pop()
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SessionLoadError, "wrong vector length"):
                load_canonical_session(root)


if __name__ == "__main__":
    unittest.main()
