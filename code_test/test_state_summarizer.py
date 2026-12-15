"""StateSummarizer 单测：趋势提炼 + 突变检测。"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_core import FlightSnapshot
from agent_core.state_summarizer import summarize


def snap(t, **o):
    base = {
        "timestamp_s": t,
        "altitude_ft": 1000,
        "altitude_msl_m": 305,
        "airspeed_kts": 120,
        "ground_speed_kts": 120,
        "vertical_speed_fpm": 500,
        "pitch_deg": 2,
        "roll_deg": 0,
        "heading_true_deg": 90,
        "gear_ratio": 0,
        "throttle_cmd": 0.5,
        "throttle_used_ratio": 0.5,
        "flaps_ratio": 0,
        "speedbrake_ratio": 0,
        "park_brake_ratio": 0,
        "left_brake_ratio": 0,
        "right_brake_ratio": 0,
    }
    base.update(o)
    return FlightSnapshot(**base)


class TestSummarizer(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertIn("no-data", summarize([]).token)
        single = summarize([snap(1.0)])
        self.assertIn("STATE", single.token)
        self.assertEqual(single.n_samples, 1)
        self.assertEqual(single.jumps, [])

    def test_normal_trend_no_jump(self):
        s = [snap(1.0 + i * 0.5, altitude_ft=1000 + i * 5) for i in range(20)]
        summ = summarize(s)
        self.assertIn("TREND", summ.token)
        self.assertNotIn("JUMP", summ.token)
        self.assertEqual(summ.n_samples, 20)
        self.assertEqual(summ.jumps, [])

    def test_jump_detected(self):
        s = [snap(1.0 + i * 0.5, airspeed_kts=120) for i in range(10)]
        s.append(
            snap(1.0 + 10 * 0.5, airspeed_kts=100)
        )  # 空速 0.5s 内突降 20kt > 阈值 8
        s.append(snap(1.0 + 11 * 0.5, airspeed_kts=100))
        summ = summarize(s)
        self.assertTrue(
            any(j.signal == "airspeed_kts" and j.delta <= -8 for j in summ.jumps)
        )
        self.assertIn("JUMP", summ.token)
        # 趋势行也要在
        self.assertIn("TREND", summ.token)

    def test_to_prompt_dict(self):
        s = [snap(1.0 + i * 0.5) for i in range(4)]
        s.append(
            snap(
                3.0,
                heading_magnetic_deg=87.0,
                roll_rate_deg_s=1.5,
                sim_paused=0.0,
                hsi_source_select=2.0,
                nav1_power=1.0,
                nav1_from_to=1.0,
                nav1_horizontal_signal=1.0,
                nav1_vertical_signal=0.0,
                nav1_lateral_deviation_dots=0.5,
                gps1_station_id="RW07R",
            )
        )
        d = summarize(s).to_prompt_dict()
        self.assertIn("token", d)
        self.assertIn("jumps", d)
        self.assertEqual(d["current"]["altitude_ft"], s[-1].altitude_ft)
        self.assertEqual(d["current"]["park_brake_ratio"], s[-1].park_brake_ratio)
        self.assertEqual(d["current"]["flight_dynamics"]["roll_rate_deg_s"], 1.5)
        self.assertFalse(d["current"]["simulation"]["paused"])
        nav = d["current"]["navigation"]
        self.assertEqual(nav["hsi_source"]["label"], "gps1")
        self.assertEqual(nav["nav1"]["from_to_label"], "to")
        self.assertTrue(nav["nav1"]["horizontal_signal_valid"])
        self.assertFalse(nav["nav1"]["vertical_signal_valid"])
        self.assertEqual(nav["gps1"]["station_id"], "RW07R")
        self.assertEqual(
            nav["deviation_sign_convention"]["lateral_positive"],
            "fly_right",
        )


if __name__ == "__main__":
    unittest.main()
