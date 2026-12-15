import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_state_monitor import (
    DEFAULT_STATE_COLLECTION_HZ,
    DEFAULT_STATE_SAMPLE_HZ,
    XPC_GETD_REQUEST_BUDGET_BYTES,
    FlightStateMonitor,
    XPlaneStateReader,
    batch_getd_drefs,
    getd_request_size_bytes,
    state_monitor_rates_from_env,
)
from agent_core.aircraft_systems import SYSTEM_DREFS


class FakeClient:
    def __init__(self):
        self.requested_drefs = []
        self.numeric_values = {
            XPlaneStateReader.DREF_AIRSPEED: 90.0,
            XPlaneStateReader.DREF_ALTITUDE: 4000.0,
            XPlaneStateReader.DREF_VVI: 100.0,
            XPlaneStateReader.DREF_GROUNDSPEED_MPS: 45.0,
            XPlaneStateReader.DREF_THROTTLE_USED: 0.5,
            XPlaneStateReader.DREF_PARK_BRAKE: 0.0,
            XPlaneStateReader.DREF_LEFT_BRAKE: 0.0,
            XPlaneStateReader.DREF_RIGHT_BRAKE: 0.0,
            XPlaneStateReader.DREF_WIND_SPEED_KT: 8.0,
            XPlaneStateReader.DREF_WIND_DIR_DEG: 270.0,
            XPlaneStateReader.DREF_RADIO_ALT_FT: 1000.0,
            XPlaneStateReader.DREF_ON_GROUND_ANY: 0.0,
        }
        self.optional_values = {
            field: float(index + 1)
            for index, (field, _) in enumerate(XPlaneStateReader.OPTIONAL_NUMERIC_DREFS)
        }
        self.optional_values.update(
            {
                "roll_rate_deg_s": 1.25,
                "pitch_rate_deg_s": -0.5,
                "yaw_rate_deg_s": 0.75,
                "angle_of_attack_deg": 4.5,
                "sideslip_deg": -1.0,
                "flight_path_pitch_deg": 2.25,
                "flight_path_heading_deg": 89.0,
                "true_airspeed_m_s": 49.5,
                "normal_load_g": 1.02,
                "axial_load_g": 0.03,
                "side_load_g": -0.01,
                "nav1_active_frequency_10hz": 11390.0,
                "nav1_lateral_deviation_dots": -0.75,
                "nav1_vertical_deviation_dots": 0.4,
                "gps1_lateral_deviation_dots": 0.25,
                "ils_outer_marker": 1.0,
            }
        )
        self.numeric_values.update(
            {
                dref: self.optional_values[field]
                for field, dref in XPlaneStateReader.OPTIONAL_NUMERIC_DREFS
            }
        )

    def getPOSI(self):
        return [22.3, 114.2, 1000.0, 2.0, -3.0, 90.0, 1.0]

    def getCTRL(self):
        return [0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0]

    def getDREFs(self, drefs):
        self.requested_drefs.append(list(drefs))
        if drefs == [dref for _, dref in XPlaneStateReader.STATION_ID_DREFS]:
            station_ids = ("DQN", "VHHH", "CH", "RW07R")
            return [
                tuple(float(value) for value in station_id.encode("ascii") + b"\0")
                for station_id in station_ids
            ]
        return [
            (self.numeric_values[dref],) if dref in self.numeric_values else ()
            for dref in drefs
        ]


class CoreOnlyClient(FakeClient):
    def getDREFs(self, drefs):
        self.requested_drefs.append(list(drefs))
        if drefs != list(XPlaneStateReader.CORE_NUMERIC_DREFS):
            raise RuntimeError("extended DataRefs are unavailable")
        return [(self.numeric_values[dref],) for dref in drefs]


class TestStateMonitorInputs(unittest.TestCase):
    def test_reader_batches_required_state_drefs(self):
        client = FakeClient()
        snapshot = XPlaneStateReader(client).read()
        all_numeric_drefs = list(XPlaneStateReader.CORE_NUMERIC_DREFS) + [
            dref for _, dref in XPlaneStateReader.OPTIONAL_NUMERIC_DREFS
        ] + list(SYSTEM_DREFS)
        expected_batches = batch_getd_drefs(all_numeric_drefs)
        self.assertGreater(len(expected_batches), 1)
        self.assertEqual(client.requested_drefs[:-1], expected_batches)
        self.assertEqual(
            client.requested_drefs[-1],
            [dref for _, dref in XPlaneStateReader.STATION_ID_DREFS],
        )
        for batch in expected_batches:
            self.assertLessEqual(
                getd_request_size_bytes(batch),
                XPC_GETD_REQUEST_BUDGET_BYTES,
            )
        self.assertEqual(snapshot.wind_direction_deg, 270.0)
        self.assertEqual(snapshot.latitude_deg, 22.3)
        self.assertEqual(snapshot.longitude_deg, 114.2)
        self.assertEqual(snapshot.roll_rate_deg_s, 1.25)
        self.assertEqual(snapshot.pitch_rate_deg_s, -0.5)
        self.assertEqual(snapshot.angle_of_attack_deg, 4.5)
        self.assertEqual(snapshot.flight_path_pitch_deg, 2.25)
        self.assertEqual(snapshot.flight_path_heading_deg, 89.0)
        self.assertEqual(snapshot.true_airspeed_m_s, 49.5)
        self.assertEqual(snapshot.normal_load_g, 1.02)
        self.assertEqual(snapshot.axial_load_g, 0.03)
        self.assertEqual(snapshot.side_load_g, -0.01)
        self.assertEqual(snapshot.nav1_active_frequency_10hz, 11390.0)
        self.assertEqual(snapshot.nav1_lateral_deviation_dots, -0.75)
        self.assertEqual(snapshot.gps1_lateral_deviation_dots, 0.25)
        self.assertEqual(snapshot.ils_outer_marker, 1.0)
        self.assertEqual(snapshot.nav1_station_id, "DQN")
        self.assertEqual(snapshot.nav2_station_id, "VHHH")
        self.assertEqual(snapshot.adf1_station_id, "CH")
        self.assertEqual(snapshot.gps1_station_id, "RW07R")

    def test_reader_falls_back_when_extended_datarefs_are_unavailable(self):
        client = CoreOnlyClient()
        snapshot = XPlaneStateReader(client).read()
        self.assertEqual(snapshot.altitude_ft, 4000.0)
        self.assertEqual(snapshot.wind_direction_deg, 270.0)
        self.assertIsNone(snapshot.roll_rate_deg_s)
        self.assertIsNone(snapshot.nav1_lateral_deviation_dots)
        self.assertIsNone(snapshot.nav1_station_id)
        self.assertEqual(
            client.requested_drefs[1], list(XPlaneStateReader.CORE_NUMERIC_DREFS)
        )

    def test_station_id_decoder_is_null_terminated_and_rejects_non_ascii(self):
        self.assertEqual(
            XPlaneStateReader._decode_ascii_row((86.0, 79.0, 82.0, 0.0, 88.0)),
            "VOR",
        )
        self.assertIsNone(XPlaneStateReader._decode_ascii_row((255.0, 0.0)))

    def test_getd_batching_rejects_invalid_name_sizes(self):
        with self.assertRaises(ValueError):
            batch_getd_drefs([""])
        with self.assertRaises(ValueError):
            batch_getd_drefs(["x" * 256])

    def test_monitor_defaults_support_reactive_control(self):
        monitor = FlightStateMonitor()
        self.assertEqual(monitor.sample_hz, DEFAULT_STATE_SAMPLE_HZ)
        self.assertEqual(monitor.collection_hz, DEFAULT_STATE_COLLECTION_HZ)
        self.assertGreaterEqual(monitor.sample_hz, 10.0)
        self.assertGreaterEqual(monitor.collection_hz, 10.0)

    def test_monitor_rates_can_be_loaded_from_environment(self):
        monitor = FlightStateMonitor.from_env(
            environ={
                "COPILOT_STATE_SAMPLE_HZ": "30",
                "COPILOT_STATE_COLLECTION_HZ": "15",
            }
        )
        self.assertEqual(monitor.sample_hz, 30.0)
        self.assertEqual(monitor.collection_hz, 15.0)

    def test_explicit_low_sample_rate_keeps_compatible_collection_rate(self):
        monitor = FlightStateMonitor(sample_hz=2.0)
        self.assertEqual(monitor.sample_hz, 2.0)
        self.assertEqual(monitor.collection_hz, 2.0)

    def test_monitor_rate_environment_rejects_invalid_values(self):
        invalid_environments = (
            {"COPILOT_STATE_SAMPLE_HZ": "not-a-number"},
            {"COPILOT_STATE_SAMPLE_HZ": "0"},
            {
                "COPILOT_STATE_SAMPLE_HZ": "10",
                "COPILOT_STATE_COLLECTION_HZ": "20",
            },
        )
        for environ in invalid_environments:
            with self.subTest(environ=environ), self.assertRaises(ValueError):
                state_monitor_rates_from_env(environ)


if __name__ == "__main__":
    unittest.main()
