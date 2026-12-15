"""One focused check of the trial dataset's temporal and label boundaries."""
import copy
import json
import unittest

from data_collection.joint_observation import ControlHistory, ObservationConfig
from data_collection.prepare_partner_understanding import BuildConfig, StateHistory, make_candidates, sft_row


class PartnerUnderstandingTest(unittest.TestCase):
    def test_future_labels_not_inputs_and_multichannel_observations(self):
        channels = [{"index": i, "name": name, "selected_source": source} for i, (name, source) in enumerate([
            ("altitude_ft", "sim/cockpit2/gauges/indicators/altitude_ft_pilot"),
            ("airspeed_kts", "sim/cockpit2/gauges/indicators/airspeed_kts_pilot"),
            ("pitch_deg", "sim/flightmodel/position/theta"),
            ("roll_deg", "sim/flightmodel/position/phi"),
            ("heading_deg", "sim/flightmodel/position/psi")])]
        controls_channels = [{"index": i, "name": name, "kind": kind, "raw": {"min": lo, "max": hi}}
                             for i, (name, kind, lo, hi) in enumerate([
                                 ("set_pitch_cmd", "continuous", -1, 1),
                                 ("set_roll_cmd", "continuous", -1, 1),
                                 ("set_throttle", "continuous", 0, 1),
                                 ("pitch_trim_up_cmd", "command_phase", 0, 4)])]
        states = [{"elapsed_us": i * 200000, "seq": i,
                   "x": [1000 + 2 * i / 5, 80 - .3 * i / 5, 1 + .1 * i / 5, 0, 90]}
                  for i in range(101)]
        controls = [{"elapsed_us": i * 50000, "seq": i,
                     "u": [.2 if i >= 160 else 0, -.3 if i >= 240 else 0, .5,
                           4 if i == 181 else 0]} for i in range(401)]
        cfg = BuildConfig()
        def generate(s, c):
            return make_candidates(StateHistory(s, channels), ControlHistory(c, controls_channels,
                                   ObservationConfig(history_s=10)), 50, cfg)[0]
        rows = generate(states, controls)
        action = next(p for p in rows if p["task"] == "partner_action")
        self.assertEqual([x["control"] for x in action["expected"]["facts"]["changed_controls"]], ["pitch_input"])
        self.assertTrue(action["expected"]["facts"]["command_activity"][0]["observed_activity"])
        forecasts = [p for p in rows if p["task"] == "partner_forecast"]
        three = next(p for p in forecasts if p["horizon_s"] == 3)
        facts = {x["field"]: x for x in three["expected"]["facts"]["states"]}
        self.assertAlmostEqual(facts["altitude_ft"]["delta"], 6)
        self.assertAlmostEqual(facts["airspeed_kts"]["delta"], -.9)
        self.assertTrue(all(p["input_end_s"] <= p["as_of_s"] == 10 for p in rows))
        visible = json.loads(sft_row(three)["prompt"][-1]["content"])
        self.assertIn("heading_true_deg", visible["state_evidence"]["signals"])
        self.assertNotIn("heading_magnetic_deg", visible["state_evidence"]["signals"])
        altered_s, altered_c = copy.deepcopy(states), copy.deepcopy(controls)
        for row in altered_s[51:]:
            row["x"][0] += 123
        for row in altered_c[201:]:
            row["u"][0] = -.8
        changed = generate(altered_s, altered_c)
        for original, later in zip(rows, changed):
            self.assertEqual(sft_row(original)["prompt"], sft_row(later)["prompt"])
        new_three = next(p for p in changed if p["task"] == "partner_forecast" and p["horizon_s"] == 3)
        self.assertNotEqual(new_three["expected"], three["expected"])
        self.assertEqual(sft_row(three, state_only=True)["completion"], sft_row(three)["completion"])
        self.assertNotIn("control_evidence", json.loads(sft_row(three, state_only=True)["prompt"][-1]["content"]))
        invalid = copy.deepcopy(states)
        invalid[20]["x"][1] = -2
        partial = generate(invalid, controls)
        self.assertNotIn("airspeed_kts", next(p for p in partial if p["task"] == "partner_forecast")["requested_fields"])


if __name__ == "__main__":
    unittest.main()
