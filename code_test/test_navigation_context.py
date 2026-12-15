import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.navigation_context import (
    build_navigation_context,
    build_navigation_trend,
    compact_snapshot,
)


def valid_nav(**overrides):
    values = {
        "hsi_source_select": 0.0,
        "nav1_power": 1.0,
        "nav1_active_frequency_10hz": 11390.0,
        "nav1_standby_frequency_10hz": 11030.0,
        "nav1_station_id": "DQN",
        "nav1_course_deg_mag": 90.0,
        "nav1_from_to": 1.0,
        "nav1_horizontal_signal": 1.0,
        "nav1_vertical_signal": 1.0,
        "nav1_glideslope_flag": 0.0,
        "nav1_lateral_deviation_dots": 0.6,
        "nav1_vertical_deviation_dots": -0.2,
        "nav1_has_dme": 1.0,
        "nav1_dme_distance_nm": 12.4,
        "adf1_power": 2.0,
        "adf1_active_frequency_khz": 350.0,
        "adf1_station_id": "CH",
        "adf1_relative_bearing_deg": 45.0,
    }
    values.update(overrides)
    return values


class TestNavigationContext(unittest.TestCase):
    def test_valid_receiver_exposes_gated_readings_and_display_frequencies(self):
        navigation = build_navigation_context(valid_nav())

        nav1 = navigation["nav1"]
        self.assertEqual(nav1["active_frequency_10hz"], 11390.0)
        self.assertEqual(nav1["active_frequency_display"], 113.9)
        self.assertEqual(nav1["frequency_unit"], "MHz")
        self.assertTrue(nav1["horizontal_signal_valid"])
        self.assertTrue(nav1["vertical_signal_valid"])
        self.assertEqual(nav1["lateral_deviation_dots"], 0.6)
        self.assertEqual(nav1["vertical_deviation_dots"], -0.2)
        self.assertEqual(nav1["dme_distance_nm"], 12.4)

        adf1 = navigation["adf1"]
        self.assertEqual(adf1["active_frequency_khz"], 350.0)
        self.assertEqual(adf1["active_frequency_display"], 350.0)
        self.assertEqual(adf1["frequency_unit"], "kHz")

    def test_legacy_adf_key_is_interpreted_as_khz_without_nav_scaling(self):
        values = valid_nav()
        values.pop("adf1_active_frequency_khz")
        values["adf1_active_frequency_10hz"] = 210.0

        adf1 = build_navigation_context(values)["adf1"]

        self.assertEqual(adf1["active_frequency_khz"], 210.0)
        self.assertEqual(adf1["active_frequency_display"], 210.0)

    def test_invalid_flags_hide_zero_deviation_and_distance(self):
        navigation = build_navigation_context(
            valid_nav(
                nav1_horizontal_signal=0.0,
                nav1_vertical_signal=0.0,
                nav1_glideslope_flag=1.0,
                nav1_has_dme=0.0,
                nav1_lateral_deviation_dots=0.0,
                nav1_vertical_deviation_dots=0.0,
                nav1_dme_distance_nm=0.0,
            )
        )
        nav1 = navigation["nav1"]
        self.assertFalse(nav1["horizontal_signal_valid"])
        self.assertFalse(nav1["vertical_signal_valid"])
        self.assertFalse(nav1["dme_valid"])
        self.assertNotIn("lateral_deviation_dots", nav1)
        self.assertNotIn("vertical_deviation_dots", nav1)
        self.assertNotIn("dme_distance_nm", nav1)

    def test_missing_flags_remain_unknown_instead_of_false(self):
        navigation = build_navigation_context({"nav1_power": 1.0})
        self.assertIsNone(navigation["nav1"]["horizontal_signal_valid"])
        self.assertIsNone(navigation["nav1"]["vertical_signal_valid"])
        self.assertIsNone(navigation["nav1"]["dme_valid"])

    def test_non_finite_values_and_non_integer_enums_are_not_mislabelled(self):
        navigation = build_navigation_context(
            {"hsi_source_select": 1.5, "nav1_power": float("nan")}
        )
        self.assertEqual(navigation["hsi_source"]["label"], "unknown")
        self.assertIsNone(navigation["nav1"]["power"])

    def test_navigation_trend_requires_same_valid_source_and_station(self):
        first = valid_nav(nav1_lateral_deviation_dots=0.6)
        latest = valid_nav(nav1_lateral_deviation_dots=-0.2)
        trend = build_navigation_trend(first, latest)
        self.assertAlmostEqual(trend["lateral_delta_dots"], -0.8)
        self.assertFalse(trend["source_changed"])
        self.assertFalse(trend["station_changed"])

        invalid_first = dict(first, nav1_horizontal_signal=0.0)
        invalid_trend = build_navigation_trend(invalid_first, latest)
        self.assertNotIn("lateral_delta_dots", invalid_trend)
        self.assertTrue(invalid_trend["lateral_valid_changed"])

    def test_compact_snapshot_keeps_zero_and_drops_only_missing_values(self):
        self.assertEqual(
            compact_snapshot({"available": 0.0, "missing": None}),
            {"available": 0.0},
        )


if __name__ == "__main__":
    unittest.main()
