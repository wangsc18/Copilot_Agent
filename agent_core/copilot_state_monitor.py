from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import xpc

from .aircraft_systems import SYSTEM_DREFS, decode_aircraft_systems
from .copilot_core import FlightSnapshot
from .data_collector import get_collector

DEFAULT_STATE_SAMPLE_HZ = 20.0
DEFAULT_STATE_COLLECTION_HZ = 10.0
MIN_STATE_RATE_HZ = 0.5
MAX_STATE_RATE_HZ = 60.0

# XPlaneConnect receives an entire GETD datagram in a 4096-byte plugin buffer.
# Leave headroom for protocol/parser differences instead of relying on the limit.
XPC_GETD_REQUEST_HEADER_BYTES = 6
XPC_GETD_REQUEST_BUDGET_BYTES = 3500
XPC_GETD_MAX_ITEMS = 255


def getd_request_size_bytes(drefs: Sequence[str]) -> int:
    """Return the wire size of a XPlaneConnect GETD request."""

    return XPC_GETD_REQUEST_HEADER_BYTES + sum(
        1 + len(dref.encode("utf-8")) for dref in drefs
    )


def batch_getd_drefs(
    drefs: Sequence[str],
    *,
    byte_budget: int = XPC_GETD_REQUEST_BUDGET_BYTES,
) -> list[list[str]]:
    """Split GETD names without exceeding its byte or one-byte count fields."""

    if byte_budget <= XPC_GETD_REQUEST_HEADER_BYTES:
        raise ValueError("GETD byte budget is too small for the protocol header")

    batches: list[list[str]] = []
    current: list[str] = []
    current_size = XPC_GETD_REQUEST_HEADER_BYTES
    for dref in drefs:
        encoded_length = len(dref.encode("utf-8"))
        if not 0 < encoded_length <= 255:
            raise ValueError("GETD DataRef names must encode to 1..255 bytes")
        item_size = 1 + encoded_length
        if XPC_GETD_REQUEST_HEADER_BYTES + item_size > byte_budget:
            raise ValueError(f"GETD DataRef exceeds request byte budget: {dref}")
        if current and (
            current_size + item_size > byte_budget
            or len(current) >= XPC_GETD_MAX_ITEMS
        ):
            batches.append(current)
            current = []
            current_size = XPC_GETD_REQUEST_HEADER_BYTES
        current.append(dref)
        current_size += item_size
    if current:
        batches.append(current)
    return batches


def _read_rate_from_env(
    environ: Mapping[str, str],
    name: str,
    default: float,
) -> float:
    raw = environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value) or not MIN_STATE_RATE_HZ <= value <= MAX_STATE_RATE_HZ:
        raise ValueError(
            f"{name} must be between {MIN_STATE_RATE_HZ:g} and {MAX_STATE_RATE_HZ:g} Hz"
        )
    return value


def state_monitor_rates_from_env(
    environ: Mapping[str, str] | None = None,
) -> tuple[float, float]:
    """Load and validate the live-state and persisted-state sampling rates."""

    source = os.environ if environ is None else environ
    sample_hz = _read_rate_from_env(
        source,
        "COPILOT_STATE_SAMPLE_HZ",
        DEFAULT_STATE_SAMPLE_HZ,
    )
    collection_hz = _read_rate_from_env(
        source,
        "COPILOT_STATE_COLLECTION_HZ",
        DEFAULT_STATE_COLLECTION_HZ,
    )
    if collection_hz > sample_hz:
        raise ValueError(
            "COPILOT_STATE_COLLECTION_HZ cannot exceed COPILOT_STATE_SAMPLE_HZ"
        )
    return sample_hz, collection_hz


def _log_state_sample(reader: XPlaneStateReader, snapshot: FlightSnapshot) -> None:
    # 数据采集钩子：DATA_COLLECTION 未启用时 get_collector() 返回 None，零开销
    collector = get_collector()
    if collector is None:
        return
    try:
        ctrl = (
            reader.client.getCTRL()
        )  # [pitch, roll, yaw, throttle, gear, flaps, speedbrake]
        controls = {
            "pitch_cmd": float(ctrl[0]),
            "roll_cmd": float(ctrl[1]),
            "yaw_cmd": float(ctrl[2]),
            "throttle": float(ctrl[3]),
            "gear": float(ctrl[4]),
            "flaps": float(ctrl[5]),
            "speedbrake": float(ctrl[6]),
        }
    except Exception:  # noqa: BLE001
        controls = None
    try:
        collector.log_state(snapshot, controls)
    except Exception:  # noqa: BLE001, S110
        pass


class PartnerSample(NamedTuple):
    snapshot: FlightSnapshot
    roll_input: float | None
    altitude_ft: float | None
    airspeed_kts: float | None


class XPlaneStateReader:
    # 统一管理 DREF 常量，避免散落硬编码
    DREF_AIRSPEED = "sim/cockpit2/gauges/indicators/airspeed_kts_pilot"
    DREF_ALTITUDE = "sim/cockpit2/gauges/indicators/altitude_ft_pilot"
    DREF_VVI = "sim/cockpit2/gauges/indicators/vvi_fpm_pilot"
    DREF_GROUNDSPEED_MPS = "sim/flightmodel/position/groundspeed"
    DREF_THROTTLE_USED = "sim/flightmodel2/engines/throttle_used_ratio"
    DREF_PARK_BRAKE = "sim/flightmodel/controls/parkbrake"
    DREF_LEFT_BRAKE = "sim/cockpit2/controls/left_brake_ratio"
    DREF_RIGHT_BRAKE = "sim/cockpit2/controls/right_brake_ratio"
    DREF_WIND_SPEED_KT = "sim/weather/wind_speed_kt[0]"
    DREF_WIND_DIR_DEG = "sim/weather/wind_direction_degt[0]"
    DREF_RADIO_ALT_FT = "sim/cockpit2/gauges/indicators/radio_altimeter_height_ft_pilot"
    DREF_ON_GROUND_ANY = "sim/flightmodel/failures/onground_any"
    DREF_PARTNER_ROLL = "sim/joystick/yoke_roll_ratio"
    CORE_NUMERIC_DREFS = (
        DREF_AIRSPEED,
        DREF_ALTITUDE,
        DREF_VVI,
        DREF_GROUNDSPEED_MPS,
        DREF_THROTTLE_USED,
        DREF_PARK_BRAKE,
        DREF_LEFT_BRAKE,
        DREF_RIGHT_BRAKE,
        DREF_WIND_SPEED_KT,
        DREF_WIND_DIR_DEG,
        DREF_RADIO_ALT_FT,
        DREF_ON_GROUND_ANY,
    )
    OPTIONAL_NUMERIC_DREFS = (
        ("heading_magnetic_deg", "sim/flightmodel/position/mag_psi"),
        ("roll_rate_deg_s", "sim/flightmodel/position/P"),
        ("pitch_rate_deg_s", "sim/flightmodel/position/Q"),
        ("yaw_rate_deg_s", "sim/flightmodel/position/R"),
        ("angle_of_attack_deg", "sim/flightmodel/position/alpha"),
        ("sideslip_deg", "sim/flightmodel/position/beta"),
        ("flight_path_pitch_deg", "sim/flightmodel/position/vpath"),
        ("flight_path_heading_deg", "sim/flightmodel/position/hpath"),
        ("true_airspeed_m_s", "sim/flightmodel/position/true_airspeed"),
        ("normal_load_g", "sim/flightmodel/forces/g_nrml"),
        ("axial_load_g", "sim/flightmodel/forces/g_axil"),
        ("side_load_g", "sim/flightmodel/forces/g_side"),
        ("pitch_control_ratio", "sim/flightmodel2/controls/pitch_ratio"),
        ("roll_control_ratio", "sim/flightmodel2/controls/roll_ratio"),
        ("yaw_control_ratio", "sim/flightmodel2/controls/heading_ratio"),
        ("actual_elevator_deg", "sim/flightmodel/controls/hstab1_elv1def"),
        ("actual_left_aileron_deg", "sim/flightmodel/controls/lail1def"),
        ("actual_right_aileron_deg", "sim/flightmodel/controls/rail1def"),
        ("actual_rudder_deg", "sim/flightmodel/controls/vstab1_rud1def"),
        ("actual_flap_ratio", "sim/flightmodel2/controls/flap_handle_deploy_ratio"),
        ("actual_speedbrake_ratio", "sim/flightmodel2/controls/speedbrake_ratio"),
        ("elevator_trim_ratio", "sim/flightmodel2/controls/elevator_trim"),
        ("aileron_trim_ratio", "sim/flightmodel2/controls/aileron_trim"),
        ("rudder_trim_ratio", "sim/flightmodel2/controls/rudder_trim"),
        ("sim_running_time_s", "sim/time/total_running_time_sec"),
        ("flight_time_s", "sim/time/total_flight_time_sec"),
        ("sim_paused", "sim/time/paused"),
        ("sim_in_replay", "sim/time/is_in_replay"),
        ("sim_speed_actual", "sim/time/sim_speed_actual"),
        ("hsi_source_select", "sim/cockpit2/radios/actuators/HSI_source_select_pilot"),
        (
            "nav1_active_frequency_10hz",
            "sim/cockpit2/radios/actuators/nav1_frequency_hz",
        ),
        (
            "nav1_standby_frequency_10hz",
            "sim/cockpit2/radios/actuators/nav1_standby_frequency_hz",
        ),
        ("nav1_power", "sim/cockpit2/radios/actuators/nav1_power"),
        ("nav1_navaid_type", "sim/cockpit2/radios/indicators/nav1_type"),
        (
            "nav1_course_deg_mag",
            "sim/cockpit2/radios/actuators/nav1_course_deg_mag_pilot",
        ),
        ("nav1_bearing_deg_mag", "sim/cockpit2/radios/indicators/nav1_bearing_deg_mag"),
        (
            "nav1_relative_bearing_deg",
            "sim/cockpit2/radios/indicators/nav1_relative_bearing_deg",
        ),
        ("nav1_from_to", "sim/cockpit2/radios/indicators/nav1_flag_from_to_pilot"),
        (
            "nav1_lateral_deviation_dots",
            "sim/cockpit2/radios/indicators/nav1_hdef_dots_pilot",
        ),
        (
            "nav1_vertical_deviation_dots",
            "sim/cockpit2/radios/indicators/nav1_vdef_dots_pilot",
        ),
        (
            "nav1_horizontal_signal",
            "sim/cockpit2/radios/indicators/nav1_display_horizontal",
        ),
        (
            "nav1_vertical_signal",
            "sim/cockpit2/radios/indicators/nav1_display_vertical",
        ),
        (
            "nav1_glideslope_flag",
            "sim/cockpit2/radios/indicators/nav1_flag_glideslope_mech",
        ),
        ("nav1_has_dme", "sim/cockpit2/radios/indicators/nav1_has_dme"),
        (
            "nav1_dme_distance_nm",
            "sim/cockpit2/radios/indicators/nav1_dme_distance_nm",
        ),
        (
            "nav2_active_frequency_10hz",
            "sim/cockpit2/radios/actuators/nav2_frequency_hz",
        ),
        (
            "nav2_standby_frequency_10hz",
            "sim/cockpit2/radios/actuators/nav2_standby_frequency_hz",
        ),
        ("nav2_power", "sim/cockpit2/radios/actuators/nav2_power"),
        ("nav2_navaid_type", "sim/cockpit2/radios/indicators/nav2_type"),
        (
            "nav2_course_deg_mag",
            "sim/cockpit2/radios/actuators/nav2_course_deg_mag_pilot",
        ),
        ("nav2_bearing_deg_mag", "sim/cockpit2/radios/indicators/nav2_bearing_deg_mag"),
        (
            "nav2_relative_bearing_deg",
            "sim/cockpit2/radios/indicators/nav2_relative_bearing_deg",
        ),
        ("nav2_from_to", "sim/cockpit2/radios/indicators/nav2_flag_from_to_pilot"),
        (
            "nav2_lateral_deviation_dots",
            "sim/cockpit2/radios/indicators/nav2_hdef_dots_pilot",
        ),
        (
            "nav2_vertical_deviation_dots",
            "sim/cockpit2/radios/indicators/nav2_vdef_dots_pilot",
        ),
        (
            "nav2_horizontal_signal",
            "sim/cockpit2/radios/indicators/nav2_display_horizontal",
        ),
        (
            "nav2_vertical_signal",
            "sim/cockpit2/radios/indicators/nav2_display_vertical",
        ),
        (
            "nav2_glideslope_flag",
            "sim/cockpit2/radios/indicators/nav2_flag_glideslope_mech",
        ),
        ("nav2_has_dme", "sim/cockpit2/radios/indicators/nav2_has_dme"),
        (
            "nav2_dme_distance_nm",
            "sim/cockpit2/radios/indicators/nav2_dme_distance_nm",
        ),
        (
            "adf1_active_frequency_khz",
            "sim/cockpit2/radios/actuators/adf1_frequency_hz",
        ),
        (
            "adf1_standby_frequency_khz",
            "sim/cockpit2/radios/actuators/adf1_standby_frequency_hz",
        ),
        ("adf1_power", "sim/cockpit2/radios/actuators/adf1_power"),
        (
            "adf1_card_heading_deg_mag",
            "sim/cockpit2/radios/actuators/adf1_card_heading_deg_mag_pilot",
        ),
        ("adf1_bearing_deg_mag", "sim/cockpit2/radios/indicators/adf1_bearing_deg_mag"),
        (
            "adf1_relative_bearing_deg",
            "sim/cockpit2/radios/indicators/adf1_relative_bearing_deg",
        ),
        ("gps1_course_deg_mag", "sim/cockpit/radios/gps_course_degtm"),
        ("gps1_power", "sim/cockpit2/radios/actuators/gps_power"),
        ("gps1_bearing_deg_mag", "sim/cockpit2/radios/indicators/gps_bearing_deg_mag"),
        (
            "gps1_relative_bearing_deg",
            "sim/cockpit2/radios/indicators/gps_relative_bearing_deg",
        ),
        ("gps1_from_to", "sim/cockpit/radios/gps_fromto"),
        (
            "gps1_lateral_deviation_dots",
            "sim/cockpit2/radios/indicators/gps_hdef_dots_pilot",
        ),
        ("gps1_vertical_deviation_dots", "sim/cockpit/radios/gps_vdef_dot"),
        ("gps1_has_vertical_guidance", "sim/cockpit/radios/gps_has_glideslope"),
        ("gps1_has_dme", "sim/cockpit2/radios/indicators/gps_has_dme"),
        ("gps1_distance_nm", "sim/cockpit2/radios/indicators/gps_dme_distance_nm"),
        ("ils_outer_marker", "sim/cockpit2/radios/indicators/over_outer_marker"),
        ("ils_middle_marker", "sim/cockpit2/radios/indicators/over_middle_marker"),
        ("ils_inner_marker", "sim/cockpit2/radios/indicators/over_inner_marker"),
    )
    STATION_ID_DREFS = (
        ("nav1_station_id", "sim/cockpit2/radios/indicators/nav1_nav_id"),
        ("nav2_station_id", "sim/cockpit2/radios/indicators/nav2_nav_id"),
        ("adf1_station_id", "sim/cockpit2/radios/indicators/adf1_nav_id"),
        ("gps1_station_id", "sim/cockpit2/radios/indicators/gps_nav_id"),
    )
    STATION_ID_REFRESH_S = 1.0

    def __init__(self, client: xpc.XPlaneConnect, *, observe_partner: bool = False):
        self.client = client
        self._observe_partner = self._read_partner_roll = observe_partner
        self._partner_roll = None
        self.partner_sample: PartnerSample | None = None
        self._station_ids = {field: None for field, _ in self.STATION_ID_DREFS}
        self._next_station_id_read_s = 0.0

    @staticmethod
    def _first(row: tuple[float, ...] | None, default: float = 0.0) -> float:
        if row is None or len(row) == 0:
            return default
        return float(row[0])

    @classmethod
    def _optional_first(cls, row: tuple[float, ...] | None) -> float | None:
        if not row:
            return None
        value = cls._first(row)
        return value if math.isfinite(value) and value != -998 else None

    @staticmethod
    def _decode_ascii_row(row: tuple[float, ...] | None) -> str | None:
        if not row:
            return None
        output = bytearray()
        for raw_value in row:
            if not math.isfinite(float(raw_value)):
                return None
            value = int(raw_value)
            if value == 0:
                break
            if value < 0 or value > 127:
                return None
            output.append(value)
        decoded = output.decode("ascii").strip()
        return decoded or None

    def _read_numeric_rows(
        self,
    ) -> tuple[list[tuple[float, ...]], dict]:
        requested = list(self.CORE_NUMERIC_DREFS)
        requested.extend(dref for _, dref in self.OPTIONAL_NUMERIC_DREFS)
        requested.extend(SYSTEM_DREFS)
        try:
            if self._read_partner_roll:
                try:
                    rows = self._read_drefs_batched([*requested, self.DREF_PARTNER_ROLL])
                    self._partner_roll = self._optional_first(rows.pop())
                except Exception:
                    # Restore the original batch even if the observer channel fails.
                    self._read_partner_roll = False
                    self._partner_roll = None
                    rows = self._read_drefs_batched(requested)
            else:
                rows = self._read_drefs_batched(requested)
        except Exception:  # noqa: BLE001
            # Unsupported extensions must not make the established core snapshot fail.
            core_rows = self._read_drefs_batched(list(self.CORE_NUMERIC_DREFS))
            return core_rows, {
                **{field: None for field, _ in self.OPTIONAL_NUMERIC_DREFS},
                "aircraft_systems": decode_aircraft_systems([], timestamp_s=time.time()),
            }

        optional_values: dict = {}
        offset = len(self.CORE_NUMERIC_DREFS)
        for index, (field, _) in enumerate(self.OPTIONAL_NUMERIC_DREFS):
            row_index = offset + index
            row = rows[row_index] if row_index < len(rows) else None
            optional_values[field] = self._optional_first(row)
        optional_values["aircraft_systems"] = decode_aircraft_systems(
            rows[offset + len(self.OPTIONAL_NUMERIC_DREFS):], timestamp_s=time.time()
        )
        return rows[:offset], optional_values

    def _read_drefs_batched(self, drefs: Sequence[str]) -> list[tuple[float, ...]]:
        rows: list[tuple[float, ...]] = []
        for batch in batch_getd_drefs(drefs):
            batch_rows = list(self.client.getDREFs(batch))
            if len(batch_rows) != len(batch):
                raise ValueError(
                    "GETD response row count does not match the requested DataRefs"
                )
            rows.extend(batch_rows)
        return rows

    def _read_station_ids(self) -> dict[str, str | None]:
        now_s = time.monotonic()
        if now_s < self._next_station_id_read_s:
            return dict(self._station_ids)
        self._next_station_id_read_s = now_s + self.STATION_ID_REFRESH_S
        try:
            rows = list(
                self.client.getDREFs([dref for _, dref in self.STATION_ID_DREFS])
            )
        except Exception:  # noqa: BLE001
            return dict(self._station_ids)
        if len(rows) != len(self.STATION_ID_DREFS):
            return dict(self._station_ids)
        for index, (field, _) in enumerate(self.STATION_ID_DREFS):
            row = rows[index] if index < len(rows) else None
            self._station_ids[field] = self._decode_ascii_row(row)
        return dict(self._station_ids)

    def _safe_get_dref(self, dref: str) -> float | None:
        # 个别 DREF 在不同机模/场景下可能不可用，读失败时返回 None
        try:
            return self._first(self.client.getDREF(dref), default=0.0)
        except Exception:  # noqa: BLE001
            return None

    def read(self) -> FlightSnapshot:
        # 单次采样：POSI + CTRL + 核心 DREF，组装成统一快照
        now_s = time.time()
        posi = self.client.getPOSI()
        ctrl = self.client.getCTRL()
        drefs, optional_values = self._read_numeric_rows()
        station_ids = self._read_station_ids()
        ground_speed_kts = self._first(drefs[3]) * 1.943844

        snapshot = FlightSnapshot(
            timestamp_s=now_s,
            altitude_ft=self._first(drefs[1]),
            altitude_msl_m=float(posi[2]),
            airspeed_kts=self._first(drefs[0]),
            ground_speed_kts=ground_speed_kts,
            vertical_speed_fpm=self._first(drefs[2]),
            pitch_deg=float(posi[3]),
            roll_deg=float(posi[4]),
            heading_true_deg=float(posi[5]),
            gear_ratio=float(posi[6]),
            throttle_cmd=float(ctrl[3]),
            throttle_used_ratio=self._first(drefs[4]),
            flaps_ratio=float(ctrl[5]),
            speedbrake_ratio=float(ctrl[6]),
            park_brake_ratio=self._first(drefs[5]),
            left_brake_ratio=self._first(drefs[6]),
            right_brake_ratio=self._first(drefs[7]),
            wind_speed_kt=self._optional_first(drefs[8] if len(drefs) > 8 else None),
            wind_direction_deg=self._optional_first(
                drefs[9] if len(drefs) > 9 else None
            ),
            radio_altitude_ft=self._optional_first(
                drefs[10] if len(drefs) > 10 else None
            ),
            on_ground_any=self._optional_first(drefs[11] if len(drefs) > 11 else None),
            latitude_deg=float(posi[0]),
            longitude_deg=float(posi[1]),
            **optional_values,
            **station_ids,
        )
        if self._observe_partner:
            self.partner_sample = PartnerSample(snapshot, self._partner_roll,
                                               self._optional_first(drefs[1]), self._optional_first(drefs[0]))
        return snapshot


class FlightStateMonitor:
    def __init__(
        self,
        *,
        xp_host: str = "127.0.0.1",
        xp_port: int = 49009,
        sample_hz: float = DEFAULT_STATE_SAMPLE_HZ,
        collection_hz: float | None = None,
        timeout_ms: int = 1000,
    ):
        sample_hz = float(sample_hz)
        collection_hz = (
            min(DEFAULT_STATE_COLLECTION_HZ, sample_hz)
            if collection_hz is None
            else float(collection_hz)
        )
        if (
            not math.isfinite(sample_hz)
            or not MIN_STATE_RATE_HZ <= sample_hz <= MAX_STATE_RATE_HZ
        ):
            raise ValueError(
                f"sample_hz must be between {MIN_STATE_RATE_HZ:g} and "
                f"{MAX_STATE_RATE_HZ:g} Hz"
            )
        if (
            not math.isfinite(collection_hz)
            or not MIN_STATE_RATE_HZ <= collection_hz <= MAX_STATE_RATE_HZ
        ):
            raise ValueError(
                f"collection_hz must be between {MIN_STATE_RATE_HZ:g} and "
                f"{MAX_STATE_RATE_HZ:g} Hz"
            )
        if collection_hz > sample_hz:
            raise ValueError("collection_hz cannot exceed sample_hz")
        self.xp_host = xp_host
        self.xp_port = xp_port
        self.sample_hz = sample_hz
        self.collection_hz = collection_hz
        self.timeout_ms = timeout_ms
        self._samples: deque[FlightSnapshot] = deque()
        self._partner_samples: deque[PartnerSample] | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_error: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        xp_host: str = "127.0.0.1",
        xp_port: int = 49009,
        timeout_ms: int = 1000,
        environ: Mapping[str, str] | None = None,
    ) -> FlightStateMonitor:
        sample_hz, collection_hz = state_monitor_rates_from_env(environ)
        return cls(
            xp_host=xp_host,
            xp_port=xp_port,
            sample_hz=sample_hz,
            collection_hz=collection_hz,
            timeout_ms=timeout_ms,
        )

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="flight_state_monitor"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _trim_locked(self, now_s: float) -> None:
        # 仅保留近 30 秒窗口，满足态势推断并控制内存
        while self._samples and (now_s - self._samples[0].timestamp_s) > 30.0:
            self._samples.popleft()

    def _run_loop(self) -> None:
        # 持续采样线程：连接失败会记录 last_error 并按周期重试
        period = 1.0 / self.sample_hz
        collection_period = 1.0 / self.collection_hz
        last_collection_s = 0.0
        while not self._stop_event.is_set():
            loop_start = time.time()
            try:
                with xpc.XPlaneConnect(
                    xpHost=self.xp_host,
                    xpPort=self.xp_port,
                    timeout=self.timeout_ms,
                ) as client:
                    reader = (XPlaneStateReader(client, observe_partner=True) if self._partner_samples is not None
                              else XPlaneStateReader(client))
                    while not self._stop_event.is_set():
                        tick = time.time()
                        snap = reader.read()
                        with self._lock:
                            self._samples.append(snap)
                            self._trim_locked(tick)
                            if self._partner_samples is not None and reader.partner_sample is not None:
                                self._partner_samples.append(reader.partner_sample)
                                while tick - self._partner_samples[0].snapshot.timestamp_s > 30.0:
                                    self._partner_samples.popleft()
                            self._last_error = None
                        if tick - last_collection_s >= collection_period:
                            _log_state_sample(reader, snap)
                            last_collection_s = tick
                        time.sleep(max(period - (time.time() - tick), 0.0))
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(max(period - (time.time() - loop_start), 0.0))

    def enable_partner_sampling(self) -> None:
        """Called before start; the observer does not add fields to planner snapshots."""
        self._partner_samples = deque()

    def get_partner_window(self, seconds: float) -> list[PartnerSample]:
        cutoff = time.time() - seconds
        with self._lock:
            return [p for p in self._partner_samples or () if p.snapshot.timestamp_s >= cutoff]

    def get_window(self, seconds: float) -> list[FlightSnapshot]:
        cutoff = time.time() - max(seconds, 0.0)
        with self._lock:
            return [s for s in self._samples if s.timestamp_s >= cutoff]

    def get_window_sampled(
        self, seconds: float, *, max_hz: float = 2.0
    ) -> list[FlightSnapshot]:
        samples = self.get_window(seconds)
        if len(samples) < 2:
            return samples
        min_interval = 1.0 / max(float(max_hz), 0.1)
        out = [samples[0]]
        last_ts = samples[0].timestamp_s
        for sample in samples[1:-1]:
            if sample.timestamp_s - last_ts >= min_interval:
                out.append(sample)
                last_ts = sample.timestamp_s
        if samples[-1] is not out[-1]:
            out.append(samples[-1])
        return out

    def get_latest(self) -> FlightSnapshot | None:
        with self._lock:
            if not self._samples:
                return None
            return self._samples[-1]

    def get_last_error(self) -> str | None:
        with self._lock:
            return self._last_error
