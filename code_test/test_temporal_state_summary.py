import unittest

import numpy as np

from agent_core.temporal_state_summary import summarize_window


class TemporalSummaryTest(unittest.TestCase):
    def test_reversal_timing_missing_data_and_past_only_window(self):
        times = np.arange(31, dtype=float)
        altitude = 1500 + 80 * (1 - np.abs(times - 15) / 15)
        fields = {"altitude_geometric_ft": altitude, "ground_speed_est_kts": np.full(31, np.nan)}
        result = summarize_window(times, fields, 30)
        value = result["signals"]["altitude_geometric_ft"]
        self.assertEqual(value["delta"], 0)
        self.assertEqual(value["max_at_s"], 15)
        self.assertEqual([s["trend"] for s in value["segments"]], ["increasing", "decreasing"])
        self.assertEqual(result["signals"]["ground_speed_est_kts"]["quality"], "unavailable")
        self.assertIsNone(result["signals"]["ground_speed_est_kts"]["current"])
        prefix = summarize_window(times[:11], {"altitude_geometric_ft": altitude[:11]}, 30)
        self.assertEqual(prefix["signals"]["altitude_geometric_ft"]["max_at_s"], 10)
        for part in prefix["signals"]["altitude_geometric_ft"]["segments"]:
            self.assertLessEqual(part["end_s"], prefix["end_s"])


if __name__ == "__main__":
    unittest.main()
