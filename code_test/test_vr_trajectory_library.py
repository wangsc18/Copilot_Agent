import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.build_vr_trajectory_library import Config, label_phases, load_stream, segment


class VRLibraryTest(unittest.TestCase):
    def test_pause_idle_and_takeoff_boundaries(self):
        t = np.arange(200, dtype=float) / 2
        points = [{"t_s": float(v), "seq": i, "segment": 0, "motion": "stationary",
                   "ground_speed_kts_est": 0} for i, v in enumerate(t)]
        ground = np.where(t < 80, 1., 0.)
        speed = np.where(t < 70, 0., np.minimum((t - 70) * 3, 40))
        sd = {"on_ground": ground, "agl_m": np.where(t < 80, 0, (t - 80) * 3),
              "ground_speed_mps": speed, "ground_speed_kts_est": speed * 1.944,
              "sim_paused": ((t >= 90) & (t < 95)).astype(float),
              "elevation_m": np.maximum(0, t - 80) * 3}
        clips, excluded = segment(points, sd, [], [], Config())
        self.assertTrue(any(e["reason"] == "simulator_paused" for e in excluded))
        self.assertTrue(any(e["reason"] == "long_idle_no_motion_or_control_activity" for e in excluded))
        self.assertTrue(all(not (c["source_start_s"] < 90 < c["source_end_s"]) for c in clips))
        first = clips[0]
        a, b = first["start_index"], first["end_index"]
        _, _, takeoffs, category = label_phases(t[a:b], {k: v[a:b] for k, v in sd.items()}, Config())
        self.assertEqual(category, "takeoff_and_airborne")
        self.assertEqual(len(takeoffs), 1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "states.jsonl"
            p.write_text('{"elapsed_us":1,"seq":0,"x":[2]}\n{"seq":', encoding="utf-8")
            rows, quality = load_stream(p, [{"name": "pitch_deg", "index": 0}], "x")
            self.assertEqual(len(rows), 1)
            self.assertEqual(quality["truncated_tail_rows"], 1)


if __name__ == "__main__":
    unittest.main()
