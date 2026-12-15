from __future__ import annotations

import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PLUGIN_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

evidence_tool = importlib.import_module("aggregate_channel_evidence")


LEGACY_STATE_NAMES = [
    "pitch_deg",
    "sim_running_time_s",
    "flight_time_s",
    *[f"legacy_state_{index:02d}" for index in range(3, 92)],
    "fms_distance_to_tod_nm",
]
APPENDED_STATE_NAMES = [
    "on_ground",
    "agl_m",
    "stall_warning_ratio",
    "engine_rpm_1",
    "fuel_flow_kg_sec_1",
    "wind_speed_kts",
    "wind_direction_deg_mag",
]


class AggregateChannelEvidenceTest(unittest.TestCase):
    def _write_json(self, path: Path, value: object) -> None:
        path.write_text(json.dumps(value), encoding="utf-8")

    def _write_session(
        self,
        root: Path,
        *,
        session_id: str,
        control_names: list[str],
        state_names: list[str],
        invalidate_last_on_ground: bool = False,
    ) -> Path:
        session = root / session_id
        session.mkdir()

        def channel_definitions(names: list[str], source_prefix: str) -> list[dict[str, object]]:
            return [
                {
                    "index": index,
                    "name": name,
                    "label": name,
                    "selected_source": f"{source_prefix}/{name}",
                    "required": False,
                }
                for index, name in enumerate(names)
            ]

        manifest = {
            "session_id": session_id,
            "mode": "generic_survey",
            "complete": True,
            "plugin": {"version": "test"},
            "profile": {"profile_id": "xp11-generic-survey-v1"},
            "aircraft": {
                "fingerprint": "REP-C172-G1000-FINGERPRINT",
                "icao": "C172",
                "description": "Synthetic REP C172 G1000",
                "acf_relative_path": "Aircraft/REP/Cessna_172SP_G1000.acf",
            },
            "control_vector_length": len(control_names),
            "state_vector_length": len(state_names),
            "control_channels": channel_definitions(control_names, "control"),
            "state_channels": channel_definitions(state_names, "state"),
            "unresolved_controls": [],
            "unresolved_required_states": [],
            "unresolved_optional_states": [],
            "state_semantics": "profile_ordered_numeric_with_validity_mask",
            "state_validity": {"field": "valid"},
        }
        setup = {
            "training_subject_id": "normal_takeoff",
            "training_subject_label": "Normal Takeoff",
        }
        summary = {
            "complete": True,
            "collection_valid": True,
            "formal_training_candidate": False,
        }
        self._write_json(session / "manifest.json", manifest)
        self._write_json(session / "session_setup_snapshot.json", setup)
        self._write_json(session / "session_summary.json", summary)

        controls: list[str] = []
        states: list[str] = []
        for frame in range(30):
            throttle = frame / 29.0
            control_values = {
                "pitch_input": ((frame % 7) - 3) / 3.0,
                "throttle_1": throttle,
                "reverse_1": throttle,
            }
            controls.append(
                json.dumps(
                    {
                        "seq": frame,
                        "u": [control_values[name] for name in control_names],
                    }
                )
            )

            state_values = {name: float(frame % 2) for name in state_names}
            state_values["pitch_deg"] = -2.0 + frame * 0.25
            state_values["sim_running_time_s"] = frame * 0.05
            state_values["flight_time_s"] = frame * 0.05
            if "on_ground" in state_values:
                state_values.update(
                    {
                        "on_ground": 1.0 if frame < 20 else 0.0,
                        "agl_m": max(0.0, (frame - 19) * 1.5),
                        "stall_warning_ratio": 0.0,
                        "engine_rpm_1": 900.0 + frame * 50.0,
                        "fuel_flow_kg_sec_1": 0.01 + frame * 0.001,
                        "wind_speed_kts": 8.0,
                        "wind_direction_deg_mag": 240.0,
                    }
                )
            valid = [True] * len(state_names)
            if invalidate_last_on_ground and frame == 29:
                valid[state_names.index("on_ground")] = False
            states.append(
                json.dumps(
                    {
                        "seq": frame,
                        "x": [state_values[name] for name in state_names],
                        "valid": valid,
                    }
                )
            )

        (session / "controls.jsonl").write_text("\n".join(controls) + "\n", encoding="utf-8")
        (session / "states.jsonl").write_text("\n".join(states) + "\n", encoding="utf-8")
        return session

    @staticmethod
    def _channels_by_name(group: dict[str, object], stream: str) -> dict[str, dict[str, object]]:
        stream_data = group[stream]
        assert isinstance(stream_data, dict)
        channels = stream_data["channels"]
        assert isinstance(channels, list)
        return {str(channel["name"]): channel for channel in channels}

    def test_aggregates_legacy_and_appended_states_by_manifest_name(self) -> None:
        self.assertEqual(93, len(LEGACY_STATE_NAMES))
        self.assertEqual(100, len(LEGACY_STATE_NAMES + APPENDED_STATE_NAMES))
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_session = self._write_session(
                root,
                session_id="legacy-93",
                control_names=["pitch_input", "throttle_1", "reverse_1"],
                state_names=LEGACY_STATE_NAMES,
            )
            new_session = self._write_session(
                root,
                session_id="appended-100",
                control_names=["reverse_1", "pitch_input", "throttle_1"],
                state_names=LEGACY_STATE_NAMES + APPENDED_STATE_NAMES,
                invalidate_last_on_ground=True,
            )

            result = evidence_tool.aggregate_sessions(
                [old_session, new_session], duplicate_sample_limit=30
            )

        self.assertEqual(2, result["session_count"])
        self.assertEqual(1, result["group_count"])
        self.assertTrue(result["candidate_only"])
        self.assertFalse(result["auto_approval_performed"])
        self.assertEqual("not_evaluated", result["approval_status"])

        group = result["groups"][0]
        self.assertEqual("REP-C172-G1000-FINGERPRINT", group["group_key"]["aircraft_fingerprint"])
        self.assertEqual("normal_takeoff", group["group_key"]["training_subject_id"])
        self.assertEqual(2, group["session_count"])

        states = self._channels_by_name(group, "states")
        self.assertEqual(60, states["pitch_deg"]["validity"]["valid_count"])
        self.assertEqual(2, states["pitch_deg"]["resolution"]["resolved_sessions"])
        self.assertEqual(0, states["pitch_deg"]["resolution"]["absent_sessions"])
        self.assertEqual(29, states["on_ground"]["validity"]["valid_count"])
        self.assertEqual(1, states["on_ground"]["validity"]["invalid_count"])
        self.assertEqual(1, states["on_ground"]["resolution"]["resolved_sessions"])
        self.assertEqual(1, states["on_ground"]["resolution"]["absent_sessions"])

        controls = self._channels_by_name(group, "controls")
        self.assertEqual(60, controls["throttle_1"]["validity"]["valid_count"])
        duplicate_refs = controls["throttle_1"]["duplicate_candidates"]
        reverse_ref = next(
            item for item in duplicate_refs if item["other_channel"] == "reverse_1"
        )
        self.assertEqual(2, reverse_ref["supporting_sessions"])
        self.assertEqual(2, reverse_ref["co_resolved_sessions"])
        self.assertEqual(1.0, reverse_ref["support_rate"])
        self.assertEqual(
            [{"value": "exact_duplicate_candidate", "sessions": 2}],
            reverse_ref["relations"],
        )

    def test_cli_emits_json_without_approval(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session = self._write_session(
                Path(temp_dir),
                session_id="cli-session",
                control_names=["pitch_input", "throttle_1", "reverse_1"],
                state_names=LEGACY_STATE_NAMES,
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = evidence_tool.main(
                    [str(session), "--duplicate-sample-limit", "30", "--compact"]
                )

        self.assertEqual(0, exit_code)
        payload = json.loads(stdout.getvalue())
        self.assertEqual("channel_evidence_aggregate", payload["artifact_kind"])
        self.assertFalse(payload["auto_approval_performed"])

    def test_candidate_is_not_a_runtime_profile(self) -> None:
        candidate_path = (
            PLUGIN_ROOT
            / "channel_candidates"
            / "xp11-rep-c172sp-g1000-v0.1.json"
        )
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        self.assertNotIn("profile_schema_version", candidate)
        self.assertEqual("evidence_only", candidate["status"])
        self.assertFalse(candidate["runtime_loadable"])
        self.assertFalse(candidate["auto_approval_allowed"])
        self.assertNotEqual("profiles", candidate_path.parent.name)

    def test_generic_survey_preserves_legacy_prefix_and_appends_seven_states(self) -> None:
        profile_path = PLUGIN_ROOT / "profiles" / "xp11-generic-survey-v1.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        state_names = [state["name"] for state in profile["states"]]
        self.assertEqual(100, len(state_names))
        self.assertEqual("fms_distance_to_tod_nm", state_names[92])
        self.assertEqual(APPENDED_STATE_NAMES, state_names[93:])
        self.assertTrue(all(not state["required"] for state in profile["states"][93:]))


if __name__ == "__main__":
    unittest.main()
