import unittest

import numpy as np
import pandas as pd

from anomaly_features import SHARED, anomaly_mask, window_features


class FeatureSmokeTest(unittest.TestCase):
    def test_observed_labels_and_causal_windows(self):
        np.testing.assert_array_equal(anomaly_mask(["0", "1", "12,10,11", "13,14,15,16,17,18,19,20"]), [False, True, True, True])
        frame = pd.DataFrame(np.arange(60).reshape(15, 4), columns=SHARED)
        original, ends = window_features(frame, SHARED, 10, 1)
        frame.iloc[10:] = 99999
        changed, _ = window_features(frame, SHARED, 10, 1)
        self.assertEqual(original.shape, (6, 24))
        self.assertEqual(ends[0], 9)
        np.testing.assert_array_equal(original[0], changed[0])
        seconds = np.arange(15)
        seconds[8:] += 3
        _, valid_ends = window_features(frame, SHARED, 10, 1, seconds=seconds)
        self.assertEqual(len(valid_ends), 0)


if __name__ == "__main__":
    unittest.main()
