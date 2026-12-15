"""One focused check for the state-only phase baseline."""

import unittest

import numpy as np
import pandas as pd

from rule_phase import classify


class RulePhaseTest(unittest.TestCase):
    def test_ground_climb_level_descent_and_pause(self):
        frame = pd.DataFrame({"second": np.arange(60), "elevation_m": 300.,
            "ground_speed_mps": 40., "vertical_speed_fpm": np.repeat([0, 400, 0, -400, 400, 0], 10),
            "on_ground": np.repeat([1, 0, 0, 0, 0, 0], 10), "active": True})
        frame.loc[:9, "ground_speed_mps"] = 0
        frame.loc[40:49, "active"] = False
        result = classify(frame)
        self.assertEqual(result.state.iloc[[9, 19, 29, 39, 49, 59]].tolist(),
                         ["ground_hold", "climb", "level", "descent", "paused", "level"])
        # A paused positive V/S must not leak into the resumed level interval.
        self.assertEqual(result.state.iloc[50], "level")
        self.assertTrue(result.ground_evidence.iloc[:40].eq("on_ground").all())


if __name__ == "__main__":
    unittest.main()
