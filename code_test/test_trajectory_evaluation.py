import unittest

import numpy as np

from tools.evaluate_trajectory_library import feature_flags, reference_facts, score_llm


class TrajectoryEvaluationTest(unittest.TestCase):
    def test_independent_reference_preserves_reversal_and_missing_history(self):
        window = {"t_s": np.array([0., 15., 30.]), "elevation_m": np.array([100., 120., 100.]),
                  "heading_deg": np.array([350., 10., 350.]), "pitch_deg": np.array([1., 2., -1.]),
                  "roll_deg": np.array([-20., 20., -20.])}
        facts = reference_facts(window)
        self.assertAlmostEqual(facts["delta_heading_deg"], 0.)
        self.assertAlmostEqual(facts["altitude_range_ft"], 20. / .3048)
        self.assertTrue(feature_flags(facts)["altitude_return_with_excursion"])
        expected = {"altitude_ft": 100., "roll_deg": 0., "altitude_source": "geometric", "ias_kts": None,
                    "engine_failure": "unknown", "attention": "quiet", "delta_altitude_30s_ft": 0.,
                    "delta_heading_30s_deg": 0., "altitude_excursion_30s_ft": 65.6}
        answer = dict(expected, delta_altitude_30s_ft=None, delta_heading_30s_deg=None,
                      altitude_excursion_30s_ft=None)
        scores = score_llm(answer, {"expected": expected}, "latest_only")
        self.assertTrue(scores["delta_altitude_30s_ft_grounded"])
        self.assertFalse(scores["delta_altitude_30s_ft_recovered"])
        self.assertFalse(score_llm(dict(answer, ias_kts=0), {"expected": expected}, "latest_only")["ias_kts"])


if __name__ == "__main__":
    unittest.main()
