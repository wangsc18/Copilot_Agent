import unittest
from types import SimpleNamespace

from agent_core.live_state_summary import LIVE_FIELDS, build_live_summary
from data_collection.prepare_state_understanding import BuildConfig, context_for, make_qa, policy_case, split_for


class StateUnderstandingDataTest(unittest.TestCase):
    def test_raw_labels_missing_signals_and_separate_policy_target(self):
        rows, snapshots = [], []
        for t in range(31):
            row = {"t_s": str(t), "altitude_ft": str(1000 + t * 5), "airspeed_kts": "",
                   "ground_speed_mps": "30", "pitch_deg": "3", "roll_deg": str(t / 10),
                   "heading_magnetic_deg": "359.9999", "vertical_speed_fpm": "300",
                   "control_throttle_1": ".8", "on_ground": "0", "agl_m": "400"}
            rows.append(row)
            values = {name: float(row[name]) if row.get(name) else None for name in LIVE_FIELDS}
            values.update(ground_speed_kts=30 * 3600 / 1852, throttle_cmd=.8)
            snapshots.append(SimpleNamespace(timestamp_s=float(t), **values))
        frame = {"temporal_evidence": build_live_summary(snapshots)}
        context = context_for(frame, rows[-1])
        _, answer = make_qa("net_change", "altitude_ft", rows, context, 0)
        self.assertEqual(answer["facts"]["delta"], 150)
        _, answer = make_qa("extrema", "altitude_ft", rows, context, 0)
        self.assertEqual(answer["facts"]["max_at_s"], 0)
        _, answer = make_qa("current", "airspeed_kts", rows, context, 0)
        self.assertEqual(answer["status"], "unknown")
        self.assertIsNone(answer["facts"]["value"])
        make_qa("current", "heading_magnetic_deg", rows, context, 0)
        case = policy_case("climb", context, rows[-1], {"as_of_s": 30})
        self.assertFalse(case["eligible_for_sft"])
        self.assertEqual(case["validation"]["flight_rollout"], "not_run")
        self.assertNotIn("phase_candidate", context)
        cfg = BuildConfig()
        self.assertEqual(split_for("20261015-154652-704", cfg), split_for("20261015-154917-190", cfg))
        self.assertNotEqual(split_for("20261015-154652-704", cfg), split_for("20260918-092754-544", cfg))


if __name__ == "__main__":
    unittest.main()
