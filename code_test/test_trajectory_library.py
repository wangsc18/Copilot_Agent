import unittest

from tools.build_trajectory_library import LibraryConfig, split_trajectory


class TestTrajectoryLibrary(unittest.TestCase):
    def test_static_pause_and_reset_partition_without_student_inference(self):
        points = []
        for i in range(320):
            moving = 70 <= i < 120 or 200 <= i < 300
            travel = max(0, min(i - 70, 50)) + max(0, min(i - 200, 100))
            points.append({"seq": i, "t_s": float(i), "segment": int(i >= 280),
                           "latitude_deg": 32 + travel * 0.0002, "longitude_deg": 105,
                           "elevation_m": 1000, "heading_deg": 359, "roll_deg": 0,
                           "pitch_deg": 0, "motion": "moving" if moving else "stationary"})
        clips, excluded = split_trajectory(points, LibraryConfig())
        self.assertEqual(len(clips), 3)
        self.assertEqual(sum(c["end_index"] - c["start_index"] for c in clips + excluded), len(points))
        self.assertTrue(any(e["reason"] == "long_static_observation" for e in excluded))
        for c in clips:
            group = points[c["start_index"]:c["end_index"]]
            self.assertEqual(len({p["segment"] for p in group}), 1)
            self.assertNotIn("subject_id", c)
        # Low speed with sustained position change is not a stationary pause.
        taxi = [dict(p, motion="stationary", segment=0) for p in points[200:280]]
        _, taxi_exclusions = split_trajectory(taxi, LibraryConfig())
        self.assertFalse(any(e["reason"] == "long_static_observation" for e in taxi_exclusions))


if __name__ == "__main__":
    unittest.main()
