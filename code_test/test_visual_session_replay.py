import unittest

from agent_core.state_summarizer import summarize
from tools.replay_visual_session import POSE_FIELDS, ReplayConfig, SOURCES, build_trajectory, replay, snapshot


class TestVisualReplay(unittest.TestCase):
    def test_pose_replay_missing_fields_wrap_reset_and_causality(self):
        channels = [{"name": name, "index": i} for i, name in enumerate(POSE_FIELDS)]
        rows = []
        for i in range(400):
            t = i / 10
            reset = i >= 200
            rows.append({"seq": i, "elapsed_us": round(t * 1e6), "valid": [True] * 6,
                         "x": [2, 6, (359 + t) % 360, 1000 + t * 2,
                               32 + t * 0.0001 + (1 if reset else 0), 105]})
        config = ReplayConfig()
        trajectory, breaks = build_trajectory(rows, channels, config)
        self.assertEqual(len(breaks), 1)
        self.assertIn("position_reset", breaks[0]["reason"])
        self.assertIsNone(trajectory[200]["ground_speed_kts_est"])
        prefix, _ = build_trajectory(rows[:250], channels, config)
        self.assertEqual(prefix, trajectory[:250])
        outputs, checks = replay(trajectory, config)
        prefix_outputs, _ = replay(prefix, config)
        self.assertEqual(prefix_outputs, outputs[:len(prefix_outputs)])
        result = summarize([snapshot(p) for p in trajectory[20:121]], field_sources=SOURCES)
        self.assertIsNone(result.trend.delta_airspeed_kts)
        self.assertAlmostEqual(result.window_metrics["delta_heading_deg"], 10)
        self.assertIn("ias=NA", result.token)
        self.assertIn("thr=NA", result.token)
        self.assertIn("alt_geom", result.token)
        self.assertFalse(any(j.signal == "heading_true_deg" for j in result.jumps))
        # 359 -> 0 -> 1 is a small turn, not a spurious 359-degree jump.
        wrapped = summarize([snapshot(p) for p in trajectory[:21]], field_sources=SOURCES)
        self.assertAlmostEqual(wrapped.window_metrics["delta_heading_deg"], 2)
        self.assertFalse(any(j.signal == "heading_true_deg" for j in wrapped.jumps))
        self.assertEqual(checks["windows"], checks["missing_fields_preserved"])
        for row in outputs:
            if row["segment"] == 1:
                self.assertLessEqual(row["summaries"]["30"]["window_s"], row["t_s"] - 20 + 1e-8)


if __name__ == "__main__":
    unittest.main()
