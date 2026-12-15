import json
import pathlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.control_sequence import CONTROL_CHANNELS
from data_collection.verify_control_codec import verify_session


def _controls() -> dict:
    return {
        "set_pitch_cmd": 0.1,
        "set_roll_cmd": 0.0,
        "set_rudder_cmd": 0.0,
        "set_throttle": 0.8,
        "set_speedbrake": 0.0,
        "set_flaps": 0.0,
        "set_gear": 1,
        "parkbrake": 0,
    }


class TestVerifyControlCodec(unittest.TestCase):
    def _write_session(self, root: Path, *, missing_parkbrake: bool) -> None:
        channels = {name: f"sim/test/{name}" for name in CONTROL_CHANNELS}
        if missing_parkbrake:
            channels.pop("parkbrake")
        manifest = {
            "session_id": "test-session",
            "control_schema_version": 2,
            "control_sample_hz": 10,
            "control_semantics": "commanded_controls",
            "control_count": len(channels),
            "control_datarefs": channels,
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        lines = []
        for tick in range(50):
            controls = _controls()
            if missing_parkbrake:
                controls.pop("parkbrake")
            lines.append(json.dumps({"t_ms": 1000 + tick * 100, "controls": controls}))
        (root / "controls.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_complete_session_reconstructs_within_tolerance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, missing_parkbrake=False)
            result = verify_session(root)
        self.assertTrue(result["train_ready"])
        self.assertEqual(result["timing_eligible_windows"], 1)
        self.assertEqual(result["windows_checked"], 1)
        self.assertEqual(result["reconstruction_failures"], 0)
        self.assertEqual(result["maximum_reconstruction_error"]["set_pitch_cmd"], 0)

    def test_missing_channel_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_session(root, missing_parkbrake=True)
            result = verify_session(root)
        self.assertFalse(result["train_ready"])
        self.assertEqual(result["timing_eligible_windows"], 1)
        self.assertEqual(result["missing_channel_counts"], {"parkbrake": 50})


if __name__ == "__main__":
    unittest.main()
