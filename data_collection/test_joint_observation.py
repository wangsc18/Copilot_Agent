"""One focused check of causal raw-input observations and the mixed QA contract."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training/state_understanding"))
from agent_core.live_state_summary import build_live_summary
from data_collection.joint_observation import ControlHistory, build_observation
from data_collection.prepare_joint_understanding import questions
from common import score_response, prompt_messages


class JointObservationTest(unittest.TestCase):
    def test_causal_raw_controls_missingness_and_joint_labels(self):
        channels = [
            {"name": "set_pitch_cmd", "index": 0, "kind": "continuous", "raw": {"min": -1, "max": 1}, "selected_source": "sim/joystick/yoke_pitch_ratio"},
            {"name": "set_roll_cmd", "index": 1, "kind": "continuous", "raw": {"min": -1, "max": 1}, "selected_source": "sim/joystick/yoke_roll_ratio"},
            {"name": "pitch_trim_up_cmd", "index": 2, "kind": "command_phase", "raw": {"min": 0, "max": 4}},
            {"name": "set_flaps", "index": 3, "kind": "latched", "raw": {"min": 0, "max": 1}},
        ]
        raw = [{"elapsed_us": i * 50000, "seq": i,
                "u": [.2 if i >= 240 else 0, -.3 if i >= 360 else 0,
                      4 if i == 341 else 0, .5 if i >= 400 else 0]} for i in range(701)]
        states = [{"t_s": i / 5, "pitch_deg": 4 if i >= 70 else 0,
                   "roll_deg": -5 if i >= 100 else 0, "airspeed_kts": 75,
                   "heading_magnetic_deg": 90, "vertical_speed_fpm": 0} for i in range(151)]
        context = {"temporal_evidence": build_live_summary([SimpleNamespace(timestamp_s=r["t_s"],
                   **{k: v for k, v in r.items() if k != "t_s"}) for r in states]),
                   "current_instruments": {}, "navigation": {}}
        before = copy.deepcopy(context)
        history = ControlHistory(raw, channels)
        window = history.window(30)
        result = build_observation(context, states, history, window)
        self.assertEqual(context, before)
        self.assertEqual(window["source_end_s"], 30)
        self.assertEqual(len(window["times"]), 601)
        signals = result["control_evidence"]["signals"]
        self.assertTrue(signals["pitch_trim_up_cmd"]["observed_activity"])
        self.assertEqual(signals["pitch_trim_up_cmd"]["last_nonidle_at_s"], -12.95)
        self.assertEqual(signals["pitch_input"]["first_change_at_s"], -18)
        self.assertEqual(signals["flap_handle"]["transitions"], [[-10, 0, .5]])
        self.assertNotIn("segments", signals["flap_handle"])
        qa = list(questions(history, window, states, result))
        self.assertTrue(qa)
        for task, _, question, target in qa:
            self.assertTrue(score_response(json.dumps(target), target, task)["correct"])
            self.assertTrue(score_response(json.dumps(target), target, task)["format_valid"])
            sample = {"prompt": [{"role": "system", "content": "Observe only."},
                                 {"role": "user", "content": json.dumps({"question": question, **result})}]}
            self.assertIn("state-control-qa-v1", prompt_messages(sample, task)[0]["content"])
        timing = next(a for t, _, _, a in qa if t == "control_timing")
        self.assertEqual(timing["facts"]["order"], "first_control_first")
        joint = next(a for t, f, _, a in qa if t == "control_state" and f == "pitch_input:pitch_deg")
        self.assertEqual(joint["facts"]["order"], "control_first")
        wrong = copy.deepcopy(joint)
        wrong["facts"]["order"] = "state_first"
        self.assertFalse(score_response(json.dumps(wrong), joint, "control_state")["correct"])
        invalid = copy.deepcopy(raw)
        invalid[280]["u"][0] = 5
        bad_history = ControlHistory(invalid, channels)
        bad_window = bad_history.window(30)
        bad = build_observation(context, states, bad_history, bad_window)
        self.assertEqual(bad["control_evidence"]["signals"]["pitch_input"]["quality"], "partial")
        self.assertNotIn("delta", bad["control_evidence"]["signals"]["pitch_input"])
        target = next(a for t, f, _, a in questions(bad_history, bad_window, states, bad) if t == "control_change" and f == "pitch_input")
        self.assertEqual(target["status"], "unknown")
        self.assertIsNone(target["facts"]["delta"])
        missing = ControlHistory(raw[:200] + raw[220:], channels)
        self.assertFalse(missing.window(30)["coverage_complete"])


if __name__ == "__main__":
    unittest.main()
