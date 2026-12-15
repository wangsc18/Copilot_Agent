import json
import pathlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from xplane_adaptive_data_collector_plugin.tools.inspect_session import inspect_session


class TestAdaptiveSessionInspector(unittest.TestCase):
    def _write_session(
        self,
        root: Path,
        *,
        with_valid_masks: bool,
        declares_valid_masks: bool = False,
    ) -> None:
        manifest = {
            "complete": True,
            "mode": "survey",
            "profile": {"profile_id": "test-profile"},
            "aircraft": {"icao": "C172", "description": "Test aircraft"},
            "sampling": {"control_hz": 20, "state_hz": 20},
            "control_vector_length": 2,
            "state_vector_length": 3,
            "control_channels": [
                {
                    "index": 0,
                    "name": "pitch_input",
                    "label": "Pitch",
                    "kind": "continuous",
                    "selected_source": "sim/joystick/yoke_pitch_ratio",
                },
                {
                    "index": 1,
                    "name": "throttle_1",
                    "label": "Throttle",
                    "kind": "continuous",
                    "selected_source": "sim/cockpit2/engine/actuators/throttle_ratio",
                },
            ],
            "state_channels": [
                {
                    "index": 0,
                    "name": "pitch_deg",
                    "label": "Pitch",
                    "selected_source": "sim/flightmodel/position/theta",
                },
                {
                    "index": 1,
                    "name": "actual_elevator_deg",
                    "label": "Elevator",
                    "selected_source": "sim/flightmodel/controls/hstab1_elv1def",
                },
                {
                    "index": 2,
                    "name": "nav1_lateral_deviation_dots",
                    "label": "NAV1 CDI",
                    "selected_source": "sim/cockpit2/radios/indicators/nav1_hdef_dots_pilot",
                },
            ],
        }
        if declares_valid_masks:
            manifest["state_semantics"] = "profile_ordered_numeric_with_validity_mask"
            manifest["state_validity"] = {
                "field": "valid",
                "scope": "per_frame_per_channel",
                "invalid_placeholder": 0,
            }
        summary = {
            "complete": True,
            "collection_valid": True,
            "formal_training_candidate": False,
            "writer_failed": False,
            "quality_reasons": [],
            "quality_warnings": [],
            "duration_s": 0.1,
            "control_frames": 3,
            "state_frames": 3,
            "read_failures": 0,
            "sampling_gaps": 0,
            "non_finite_values": 0,
        }
        controls = [
            {"seq": 0, "u": [0.0, 0.0]},
            {"seq": 1, "u": [0.25, 0.0]},
            {"seq": 2, "u": [0.25, 1.0]},
        ]
        states = [
            {"seq": 0, "x": [0.0, -1.0, 0.0]},
            {"seq": 1, "x": [1.0, 99.0, 0.5]},
            {"seq": 2, "x": [2.0, -2.0, 1.0]},
        ]
        if with_valid_masks:
            states[0]["valid"] = [True, True, False]
            states[1]["valid"] = [True, False, True]
            states[2]["valid"] = [True, True, True]
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (root / "session_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (root / "controls.jsonl").write_text(
            "\n".join(json.dumps(row) for row in controls) + "\n", encoding="utf-8"
        )
        (root / "states.jsonl").write_text(
            "\n".join(json.dumps(row) for row in states) + "\n", encoding="utf-8"
        )

    def test_legacy_rows_without_valid_mask_are_all_valid(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "中文 Session"
            root.mkdir()
            self._write_session(root, with_valid_masks=False)
            report = inspect_session(root)

        pitch = report["states"]["channels"][0]
        self.assertEqual(pitch["min"], 0.0)
        self.assertEqual(pitch["max"], 2.0)
        self.assertEqual(pitch["change_count"], 2)
        self.assertEqual(pitch["valid_count"], 3)
        self.assertAlmostEqual(pitch["zero_rate"], 1 / 3)
        self.assertEqual(pitch["availability"], "available")
        self.assertEqual(pitch["activity"], "varied")
        self.assertEqual(report["quality"]["recorded_status"], "PASSED")
        self.assertEqual(report["quality"]["inspection_status"], "PASSED")

    def test_valid_mask_excludes_invalid_placeholders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=True)
            report = inspect_session(root)

        elevator = report["states"]["channels"][1]
        self.assertEqual(elevator["min"], -2.0)
        self.assertEqual(elevator["max"], -1.0)
        self.assertEqual(elevator["valid_count"], 2)
        self.assertEqual(elevator["invalid_count"], 1)
        self.assertEqual(elevator["change_count"], 0)
        self.assertEqual(elevator["availability"], "partial")
        self.assertEqual(elevator["activity"], "varied")

        nav = report["states"]["channels"][2]
        self.assertEqual(nav["valid_count"], 2)
        self.assertEqual(nav["min"], 0.5)
        self.assertEqual(nav["max"], 1.0)
        self.assertEqual(nav["change_count"], 1)
        self.assertEqual(nav["zero_rate"], 0.0)

    def test_declared_validity_contract_rejects_rows_without_masks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(
                root,
                with_valid_masks=False,
                declares_valid_masks=True,
            )
            report = inspect_session(root)

        self.assertTrue(report["states"]["valid_mask_required"])
        self.assertEqual(report["states"]["valid_mask_mismatch_count"], 3)
        self.assertEqual(report["states"]["channels"][0]["valid_count"], 0)
        self.assertEqual(
            report["states"]["channels"][0]["availability"],
            "unavailable",
        )
        self.assertEqual(report["quality"]["inspection_status"], "FAILED")

    def test_declared_validity_contract_rejects_mixed_mask_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(
                root,
                with_valid_masks=True,
                declares_valid_masks=True,
            )
            rows = [
                json.loads(line)
                for line in (root / "states.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            del rows[1]["valid"]
            (root / "states.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            report = inspect_session(root)

        self.assertEqual(report["states"]["valid_mask_mismatch_count"], 1)
        self.assertEqual(report["states"]["channels"][0]["valid_count"], 2)
        self.assertEqual(report["states"]["channels"][0]["invalid_count"], 1)
        self.assertEqual(report["quality"]["inspection_status"], "FAILED")

    def test_unresolved_manifest_channels_are_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=False)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["unresolved_controls"] = ["throttle_2"]
            manifest["unresolved_required_states"] = ["airspeed_kts"]
            manifest["unresolved_optional_states"] = ["gps1_distance_nm"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = inspect_session(root)

        self.assertEqual(
            report["channel_resolution"],
            {
                "unresolved_controls": ["throttle_2"],
                "unresolved_required_states": ["airspeed_kts"],
                "unresolved_optional_states": ["gps1_distance_nm"],
            },
        )

    def test_tiny_control_jitter_is_not_meaningful_activity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=False)
            controls = [
                {"seq": 0, "u": [0.0, 0.0]},
                {"seq": 1, "u": [0.000005, 0.0]},
                {"seq": 2, "u": [-0.000005, 0.0]},
            ]
            (root / "controls.jsonl").write_text(
                "\n".join(json.dumps(row) for row in controls) + "\n",
                encoding="utf-8",
            )
            report = inspect_session(root)

        pitch = report["controls"]["channels"][0]
        self.assertEqual(pitch["change_count"], 2)
        self.assertEqual(pitch["meaningful_change_count"], 0)
        self.assertAlmostEqual(pitch["span"], 0.00001)
        self.assertEqual(pitch["activity"], "constant")

    def test_control_pairwise_candidates_find_duplicate_and_scaled_channels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=False)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["control_vector_length"] = 4
            manifest["control_channels"] = [
                {
                    "index": 0,
                    "name": "roll_input",
                    "label": "Roll",
                    "kind": "continuous",
                    "selected_source": "sim/joystick/yoke_roll_ratio",
                },
                {
                    "index": 1,
                    "name": "duplicate_roll",
                    "label": "Duplicate roll",
                    "kind": "continuous",
                    "selected_source": "test/duplicate_roll",
                },
                {
                    "index": 2,
                    "name": "rudder_input",
                    "label": "Rudder",
                    "kind": "continuous",
                    "selected_source": "sim/joystick/yoke_heading_ratio",
                },
                {
                    "index": 3,
                    "name": "constant_channel",
                    "label": "Constant",
                    "kind": "continuous",
                    "selected_source": "test/constant",
                },
            ]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            values = (-1.0, -0.5, 0.0, 0.5, 1.0)
            controls = [
                {
                    "seq": seq,
                    "u": [
                        values[seq % len(values)],
                        values[seq % len(values)],
                        0.2 * values[seq % len(values)],
                        0.5,
                    ],
                }
                for seq in range(25)
            ]
            (root / "controls.jsonl").write_text(
                "\n".join(json.dumps(row) for row in controls) + "\n",
                encoding="utf-8",
            )
            report = inspect_session(root, "controls")

        candidates = report["controls"]["pairwise_candidates"]
        duplicate = next(
            item
            for item in candidates
            if item["x_name"] == "roll_input" and item["y_name"] == "duplicate_roll"
        )
        coupling = next(
            item
            for item in candidates
            if item["x_name"] == "roll_input" and item["y_name"] == "rudder_input"
        )
        self.assertEqual(duplicate["relation"], "exact_duplicate_candidate")
        self.assertTrue(duplicate["candidate_only"])
        self.assertEqual(duplicate["overlap"], 25)
        self.assertAlmostEqual(duplicate["slope"], 1.0)
        self.assertEqual(coupling["relation"], "affine_coupling_candidate")
        self.assertAlmostEqual(coupling["slope"], 0.2)
        self.assertAlmostEqual(coupling["intercept"], 0.0)
        self.assertAlmostEqual(coupling["r_squared"], 1.0)
        self.assertFalse(
            any(
                "constant_channel" in (item["x_name"], item["y_name"])
                for item in candidates
            )
        )

    def test_group_selects_manifest_mapped_channels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=False)
            navigation = inspect_session(root, "navigation")
            controls = inspect_session(root, "controls")
            dynamic = inspect_session(root, "dynamic")

        self.assertEqual(navigation["controls"]["channels"], [])
        self.assertEqual(
            [channel["name"] for channel in navigation["states"]["channels"]],
            ["nav1_lateral_deviation_dots"],
        )
        self.assertEqual(
            [channel["name"] for channel in controls["controls"]["channels"]],
            ["pitch_input", "throttle_1"],
        )
        self.assertEqual(
            [channel["name"] for channel in controls["states"]["channels"]],
            ["actual_elevator_deg"],
        )
        self.assertEqual(
            [channel["name"] for channel in dynamic["states"]["channels"]],
            ["pitch_deg"],
        )

    def test_schema_v2_reports_modalities_independently(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=False)
            summary_path = root / "session_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.update(
                {
                    "schema_version": 2,
                    "telemetry_usable": True,
                    "audio_usable": False,
                    "video_usable": True,
                    "multimodal_usable": False,
                }
            )
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            (root / "audio_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "attempted": True,
                        "capture_valid": False,
                        "header_finalized": True,
                        "coverage_ratio": 0.4,
                        "reconnect_attempts": 5,
                        "sustained_audio_activity_detected": False,
                        "terminal_error": "endpoint invalidated",
                    }
                ),
                encoding="utf-8",
            )
            (root / "video_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 3,
                        "attempted": True,
                        "capture_valid": True,
                        "content_valid": True,
                        "source": {"filename": "screen_recording.avi"},
                        "processing": {
                            "state": "completed",
                            "output_filename": "screen_recording.mp4",
                        },
                    }
                ),
                encoding="utf-8",
            )
            report = inspect_session(root)

        self.assertEqual(report["modalities"]["telemetry"]["status"], "USABLE")
        self.assertEqual(report["modalities"]["audio"]["status"], "UNUSABLE")
        self.assertTrue(report["modalities"]["audio"]["header_finalized"])
        self.assertEqual(report["modalities"]["audio"]["reconnect_attempts"], 5)
        self.assertEqual(
            report["modalities"]["audio"]["terminal_error"],
            "endpoint invalidated",
        )
        self.assertEqual(report["modalities"]["video"]["status"], "USABLE")
        self.assertEqual(report["modalities"]["video"]["processing_state"], "completed")
        self.assertEqual(
            report["modalities"]["video"]["output_filename"],
            "screen_recording.mp4",
        )
        self.assertFalse(report["modalities"]["multimodal_usable"])

    def test_legacy_session_derives_telemetry_without_requiring_modalities(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, with_valid_masks=False)
            report = inspect_session(root)

        self.assertEqual(report["modalities"]["telemetry"]["status"], "USABLE")
        self.assertEqual(report["modalities"]["audio"]["status"], "NOT_RECORDED")
        self.assertEqual(report["modalities"]["video"]["status"], "NOT_RECORDED")
        self.assertFalse(report["modalities"]["multimodal_usable"])


if __name__ == "__main__":
    unittest.main()
