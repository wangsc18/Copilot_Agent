from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import Any

HSI_SOURCE_LABELS = {0: "nav1", 1: "nav2", 2: "gps1"}
FROM_TO_LABELS = {0: "flag", 1: "to", 2: "from"}
NAVIGATION_QUERY_FIELDS = frozenset(
    {
        "navigation",
        "hsi_source",
        "nav_receivers",
        "nav1",
        "nav2",
        "vor",
        "adf1",
        "ils",
        "localizer",
        "glideslope",
        "gps1",
        "cdi",
        "obs",
        "dme",
    }
)


def _values(snapshot: Any) -> Mapping[str, Any]:
    if isinstance(snapshot, Mapping):
        return snapshot
    if is_dataclass(snapshot):
        return asdict(snapshot)
    return vars(snapshot)


def _number(values: Mapping[str, Any], key: str) -> float | None:
    value = values.get(key)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _text(values: Mapping[str, Any], key: str) -> str | None:
    value = values.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _flag(values: Mapping[str, Any], key: str) -> bool | None:
    value = _number(values, key)
    return None if value is None else bool(value)


def _enum_label(value: float | None, labels: Mapping[int, str]) -> str | None:
    if value is None:
        return None
    if not value.is_integer():
        return "unknown"
    return labels.get(int(value), "unknown")


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _powered(value: float | None) -> bool | None:
    return None if value is None else value > 0.0


def _valid_if(power: bool | None, signal: bool | None) -> bool | None:
    if power is False or signal is False:
        return False
    if power is True and signal is True:
        return True
    return None


def compact_snapshot(snapshot: Any) -> dict[str, Any]:
    """Serialize a flat snapshot without duplicating unavailable DataRefs as null."""

    return _present(_values(snapshot))


def _frequency_fields(
    active_raw: float | None,
    standby_raw: float | None,
    *,
    unit: str,
) -> dict[str, Any]:
    return _present(
        {
            "active_frequency_10hz": active_raw,
            "active_frequency_display": (
                None if active_raw is None else active_raw / 100.0
            ),
            "standby_frequency_10hz": standby_raw,
            "standby_frequency_display": (
                None if standby_raw is None else standby_raw / 100.0
            ),
            "frequency_unit": unit,
        }
    )


def _adf_frequency_fields(
    active_khz: float | None,
    standby_khz: float | None,
) -> dict[str, Any]:
    return _present(
        {
            "active_frequency_khz": active_khz,
            "active_frequency_display": active_khz,
            "standby_frequency_khz": standby_khz,
            "standby_frequency_display": standby_khz,
            "frequency_unit": "kHz",
        }
    )


def _build_nav_receiver(values: Mapping[str, Any], receiver: str) -> dict[str, Any]:
    power_raw = _number(values, f"{receiver}_power")
    power = _powered(power_raw)
    horizontal_signal = _flag(values, f"{receiver}_horizontal_signal")
    vertical_signal = _flag(values, f"{receiver}_vertical_signal")
    glideslope_flagged = _flag(values, f"{receiver}_glideslope_flag")
    has_dme = _flag(values, f"{receiver}_has_dme")

    horizontal_valid = _valid_if(power, horizontal_signal)
    vertical_valid = _valid_if(power, vertical_signal)
    if glideslope_flagged is True:
        vertical_valid = False
    elif glideslope_flagged is None and vertical_valid is True:
        vertical_valid = None
    dme_valid = _valid_if(power, has_dme)
    from_to_raw = _number(values, f"{receiver}_from_to")

    active_frequency = _number(values, f"{receiver}_active_frequency_10hz")
    standby_frequency = _number(values, f"{receiver}_standby_frequency_10hz")
    result = _present(
        {
            "power": power,
            "station_id": _text(values, f"{receiver}_station_id"),
            "navaid_type_raw": _number(values, f"{receiver}_navaid_type"),
            "course_deg_mag": _number(values, f"{receiver}_course_deg_mag"),
            "bearing_deg_mag": _number(values, f"{receiver}_bearing_deg_mag"),
            "relative_bearing_deg": _number(
                values, f"{receiver}_relative_bearing_deg"
            ),
            "from_to_raw": from_to_raw,
            "from_to_label": _enum_label(from_to_raw, FROM_TO_LABELS),
            "horizontal_signal_valid": horizontal_valid,
            "vertical_signal_valid": vertical_valid,
            "glideslope_flagged": glideslope_flagged,
            "dme_valid": dme_valid,
        }
    )
    result.update(
        {
            "power": power,
            "horizontal_signal_valid": horizontal_valid,
            "vertical_signal_valid": vertical_valid,
            "glideslope_flagged": glideslope_flagged,
            "dme_valid": dme_valid,
        }
    )
    result.update(
        _frequency_fields(active_frequency, standby_frequency, unit="MHz")
    )
    if horizontal_valid:
        deviation = _number(values, f"{receiver}_lateral_deviation_dots")
        if deviation is not None:
            result["lateral_deviation_dots"] = deviation
    if vertical_valid:
        deviation = _number(values, f"{receiver}_vertical_deviation_dots")
        if deviation is not None:
            result["vertical_deviation_dots"] = deviation
    if dme_valid:
        distance = _number(values, f"{receiver}_dme_distance_nm")
        if distance is not None:
            result["dme_distance_nm"] = distance
    return result


def _build_adf(values: Mapping[str, Any]) -> dict[str, Any]:
    power_mode = _number(values, "adf1_power")
    station_id = _text(values, "adf1_station_id")
    power = _powered(power_mode)
    signal_valid = False if power is False else (True if power is True and station_id else None)
    active_frequency = _number(values, "adf1_active_frequency_khz")
    standby_frequency = _number(values, "adf1_standby_frequency_khz")
    if active_frequency is None:
        active_frequency = _number(values, "adf1_active_frequency_10hz")
    if standby_frequency is None:
        standby_frequency = _number(values, "adf1_standby_frequency_10hz")
    result = _present(
        {
            "power_mode": power_mode,
            "power": power,
            "station_id": station_id,
            "card_heading_deg_mag": _number(values, "adf1_card_heading_deg_mag"),
            "signal_valid": signal_valid,
            "signal_validity_source": "station_identifier",
        }
    )
    result["power"] = power
    result["signal_valid"] = signal_valid
    result.update(_adf_frequency_fields(active_frequency, standby_frequency))
    if signal_valid:
        result.update(
            _present(
                {
                    "bearing_deg_mag": _number(values, "adf1_bearing_deg_mag"),
                    "relative_bearing_deg": _number(
                        values, "adf1_relative_bearing_deg"
                    ),
                }
            )
        )
    return result


def _build_gps(values: Mapping[str, Any]) -> dict[str, Any]:
    power_raw = _number(values, "gps1_power")
    power = _powered(power_raw)
    from_to_raw = _number(values, "gps1_from_to")
    from_to_label = _enum_label(from_to_raw, FROM_TO_LABELS)
    vertical_guidance = _flag(values, "gps1_has_vertical_guidance")
    has_distance = _flag(values, "gps1_has_dme")
    from_to_valid = (
        None if from_to_label in {None, "unknown"} else from_to_label != "flag"
    )
    horizontal_valid = _valid_if(power, from_to_valid)
    vertical_valid = _valid_if(power, vertical_guidance)
    distance_valid = _valid_if(power, has_distance)
    result = _present(
        {
            "power": power,
            "station_id": _text(values, "gps1_station_id"),
            "course_deg_mag": _number(values, "gps1_course_deg_mag"),
            "bearing_deg_mag": _number(values, "gps1_bearing_deg_mag"),
            "relative_bearing_deg": _number(values, "gps1_relative_bearing_deg"),
            "from_to_raw": from_to_raw,
            "from_to_label": from_to_label,
            "horizontal_signal_valid": horizontal_valid,
            "vertical_guidance_valid": vertical_valid,
            "distance_valid": distance_valid,
        }
    )
    result.update(
        {
            "power": power,
            "horizontal_signal_valid": horizontal_valid,
            "vertical_guidance_valid": vertical_valid,
            "distance_valid": distance_valid,
        }
    )
    if horizontal_valid:
        deviation = _number(values, "gps1_lateral_deviation_dots")
        if deviation is not None:
            result["lateral_deviation_dots"] = deviation
    if vertical_valid:
        deviation = _number(values, "gps1_vertical_deviation_dots")
        if deviation is not None:
            result["vertical_deviation_dots"] = deviation
    if distance_valid:
        distance = _number(values, "gps1_distance_nm")
        if distance is not None:
            result["distance_nm"] = distance
    return result


def build_navigation_context(snapshot: Any) -> dict[str, Any]:
    """Build one validity-gated representation of cockpit navigation indications."""

    values = _values(snapshot)
    hsi_raw = _number(values, "hsi_source_select")
    context = {
        "deviation_sign_convention": {
            "lateral_positive": "fly_right",
            "vertical_positive": "fly_up",
        },
        "hsi_source": _present(
            {
                "raw": hsi_raw,
                "label": _enum_label(hsi_raw, HSI_SOURCE_LABELS),
            }
        ),
        "nav1": _build_nav_receiver(values, "nav1"),
        "nav2": _build_nav_receiver(values, "nav2"),
        "adf1": _build_adf(values),
        "gps1": _build_gps(values),
        "ils_markers": _present(
            {
                "outer": _flag(values, "ils_outer_marker"),
                "middle": _flag(values, "ils_middle_marker"),
                "inner": _flag(values, "ils_inner_marker"),
            }
        ),
    }
    return context


def compact_navigation_status(navigation: Mapping[str, Any]) -> dict[str, Any]:
    source = navigation.get("hsi_source", {}).get("label")
    active = navigation.get(source, {}) if source in HSI_SOURCE_LABELS.values() else {}
    return {
        "hsi_source": source,
        "station_id": active.get("station_id"),
        "lateral_valid": active.get("horizontal_signal_valid"),
        "lateral_deviation_dots": active.get("lateral_deviation_dots"),
        "vertical_valid": (
            active.get("vertical_signal_valid")
            if source in {"nav1", "nav2"}
            else active.get("vertical_guidance_valid")
        ),
        "vertical_deviation_dots": active.get("vertical_deviation_dots"),
        "distance_valid": (
            active.get("dme_valid")
            if source in {"nav1", "nav2"}
            else active.get("distance_valid")
        ),
        "distance_nm": (
            active.get("dme_distance_nm")
            if source in {"nav1", "nav2"}
            else active.get("distance_nm")
        ),
    }


def _display_number(value: Any, decimals: int = 1) -> str | None:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return f"{float(value):.{decimals}f}"


def _format_frequency(receiver: Mapping[str, Any]) -> str | None:
    value = _display_number(receiver.get("active_frequency_display"), 2)
    unit = receiver.get("frequency_unit")
    return f"{value} {unit}" if value is not None and unit else None


def _format_deviation(value: Any, *, vertical: bool, lang: str) -> str | None:
    number = _display_number(value, 1)
    if number is None:
        return None
    numeric = float(value)
    if abs(numeric) <= 0.05:
        return "centered" if lang == "en" else "居中"
    if vertical:
        direction = (
            "fly up"
            if numeric > 0 and lang == "en"
            else "fly down"
            if lang == "en"
            else "向上修正"
            if numeric > 0
            else "向下修正"
        )
    else:
        direction = (
            "fly right"
            if numeric > 0 and lang == "en"
            else "fly left"
            if lang == "en"
            else "向右修正"
            if numeric > 0
            else "向左修正"
        )
    return (
        f"{number} dots, {direction}"
        if lang == "en"
        else f"{number} 点，{direction}"
    )


def _format_bearing(
    receiver: Mapping[str, Any],
    *,
    prefer_relative: bool,
    lang: str,
) -> str | None:
    keys = (
        ("relative_bearing_deg", "relative bearing", "相对方位"),
        ("bearing_deg_mag", "magnetic bearing", "磁方位"),
    )
    if not prefer_relative:
        keys = tuple(reversed(keys))
    for key, label_en, label_zh in keys:
        bearing = _display_number(receiver.get(key), 0)
        if bearing is not None:
            label = label_en if lang == "en" else label_zh
            return f"{label} {bearing} degrees" if lang == "en" else f"{label} {bearing} 度"
    return None


def _unavailable(label_en: str, label_zh: str, *, lang: str) -> str:
    return (
        f"{label_en} unavailable"
        if lang == "en"
        else f"{label_zh}无有效指示"
    )


def _format_nav_receiver(
    source: str,
    receiver: Mapping[str, Any],
    requested: set[str],
    *,
    lang: str,
) -> str:
    name = source.upper()
    if receiver.get("power") is False:
        return f"{name} is off." if lang == "en" else f"{name} 已关闭。"

    station = receiver.get("station_id")
    frequency = _format_frequency(receiver)
    identity = " ".join(str(item) for item in (station, frequency) if item)
    prefix = f"{name} {identity}" if identity else name
    details: list[str] = []
    course = _display_number(receiver.get("course_deg_mag"), 0)
    from_to = receiver.get("from_to_label")

    wants_lateral = bool(
        requested
        & {
            "navigation",
            "nav_receivers",
            "nav1",
            "nav2",
            "vor",
            "ils",
            "localizer",
            "cdi",
        }
    )
    wants_vertical = bool(requested & {"ils", "glideslope"})
    wants_course = bool(requested & {"navigation", "nav_receivers", "nav1", "nav2", "vor", "ils", "obs"})
    wants_dme = bool(requested & {"navigation", "nav_receivers", "nav1", "nav2", "vor", "ils", "dme"})
    wants_bearing = bool(requested & {"navigation", "nav_receivers", "nav1", "nav2", "vor"})

    if wants_course:
        if course is None:
            if requested == {"obs"}:
                details.append(_unavailable("OBS course", "OBS 航道", lang=lang))
        else:
            details.append(
                f"OBS {course} degrees" if lang == "en" else f"OBS {course} 度"
            )
        if from_to in {"to", "from"}:
            details.append(from_to.upper())

    if wants_bearing:
        bearing = _format_bearing(receiver, prefer_relative=False, lang=lang)
        if bearing:
            details.append(bearing)

    if wants_lateral:
        deviation = None
        if receiver.get("horizontal_signal_valid") is True:
            deviation = _format_deviation(
                receiver.get("lateral_deviation_dots"),
                vertical=False,
                lang=lang,
            )
        details.append(
            f"CDI {deviation}"
            if deviation
            else _unavailable("CDI", "CDI", lang=lang)
        )

    if wants_vertical:
        deviation = None
        if receiver.get("vertical_signal_valid") is True:
            deviation = _format_deviation(
                receiver.get("vertical_deviation_dots"),
                vertical=True,
                lang=lang,
            )
        details.append(
            (f"glideslope {deviation}" if lang == "en" else f"下滑道 {deviation}")
            if deviation
            else _unavailable("glideslope", "下滑道", lang=lang)
        )

    if wants_dme:
        distance = (
            _display_number(receiver.get("dme_distance_nm"), 1)
            if receiver.get("dme_valid") is True
            else None
        )
        if distance is not None:
            details.append(f"DME {distance} NM")
        elif requested == {"dme"}:
            details.append(_unavailable("DME", "DME", lang=lang))

    if not details:
        details.append(_unavailable("navigation signal", "导航信号", lang=lang))
    separator = ", " if lang == "en" else "，"
    return prefix + ": " + separator.join(details) + "."


def _format_adf(receiver: Mapping[str, Any], *, lang: str) -> str:
    if receiver.get("power") is False:
        return "ADF is off." if lang == "en" else "ADF 已关闭。"
    frequency = _format_frequency(receiver)
    station = receiver.get("station_id")
    identity = " ".join(str(item) for item in (station, frequency) if item)
    if receiver.get("signal_valid") is not True:
        if lang == "en":
            tuned = f" tuned to {frequency}" if frequency else ""
            return f"ADF{tuned}, but no valid NDB bearing is available."
        tuned = f"已调谐 {frequency}，" if frequency else ""
        return f"ADF {tuned}当前没有有效的 NDB 方位指示。"
    bearing = _format_bearing(receiver, prefer_relative=True, lang=lang)
    if bearing is None:
        return _unavailable("ADF bearing", "ADF 方位", lang=lang) + "."
    prefix = f"ADF {identity}" if identity else "ADF"
    return f"{prefix}: {bearing}." if lang == "en" else f"{prefix}：{bearing}。"


def _format_gps(
    receiver: Mapping[str, Any],
    requested: set[str],
    *,
    lang: str,
) -> str:
    if receiver.get("power") is False:
        return "GPS is off." if lang == "en" else "GPS 已关闭。"
    station = receiver.get("station_id")
    prefix = f"GPS {station}" if station else "GPS"
    details: list[str] = []
    if requested & {"navigation", "gps1"}:
        bearing = _format_bearing(receiver, prefer_relative=False, lang=lang)
        if bearing:
            details.append(bearing)
    if requested & {"navigation", "gps1", "cdi"}:
        deviation = (
            _format_deviation(
                receiver.get("lateral_deviation_dots"),
                vertical=False,
                lang=lang,
            )
            if receiver.get("horizontal_signal_valid") is True
            else None
        )
        details.append(
            f"CDI {deviation}"
            if deviation
            else _unavailable("CDI", "CDI", lang=lang)
        )
    if requested & {"navigation", "gps1", "obs"}:
        course = _display_number(receiver.get("course_deg_mag"), 0)
        if course is not None:
            details.append(
                f"course {course} degrees" if lang == "en" else f"航道 {course} 度"
            )
        elif requested == {"obs"}:
            details.append(_unavailable("course", "航道", lang=lang))
    if requested & {"navigation", "gps1", "glideslope"}:
        deviation = (
            _format_deviation(
                receiver.get("vertical_deviation_dots"),
                vertical=True,
                lang=lang,
            )
            if receiver.get("vertical_guidance_valid") is True
            else None
        )
        if deviation:
            details.append(
                f"vertical guidance {deviation}"
                if lang == "en"
                else f"垂直引导 {deviation}"
            )
        elif requested == {"glideslope"}:
            details.append(_unavailable("vertical guidance", "垂直引导", lang=lang))
    if requested & {"navigation", "gps1", "dme"}:
        distance = (
            _display_number(receiver.get("distance_nm"), 1)
            if receiver.get("distance_valid") is True
            else None
        )
        if distance is not None:
            details.append(f"distance {distance} NM" if lang == "en" else f"距离 {distance} 海里")
        elif requested == {"dme"}:
            details.append(_unavailable("distance", "距离", lang=lang))
    if not details:
        details.append(_unavailable("guidance", "引导", lang=lang))
    separator = ", " if lang == "en" else "，"
    return prefix + ": " + separator.join(details) + "."


def format_navigation_query(
    navigation: Mapping[str, Any],
    requested_fields: tuple[str, ...] | set[str],
    *,
    lang: str,
) -> str | None:
    """Render only the navigation instrument(s) explicitly requested by the pilot."""

    requested = set(requested_fields) & NAVIGATION_QUERY_FIELDS
    if not requested:
        return None
    source = navigation.get("hsi_source", {}).get("label")
    if requested == {"hsi_source"}:
        if source in HSI_SOURCE_LABELS.values():
            label = source.upper()
            return (
                f"The selected HSI source is {label}."
                if lang == "en"
                else f"当前 HSI 导航源为 {label}。"
            )
        return _unavailable("HSI source", "HSI 导航源", lang=lang) + "."

    if "adf1" in requested:
        return _format_adf(navigation.get("adf1", {}), lang=lang)
    if "gps1" in requested:
        return _format_gps(navigation.get("gps1", {}), requested, lang=lang)

    nav_source: str | None = None
    if "nav1" in requested:
        nav_source = "nav1"
    elif "nav2" in requested:
        nav_source = "nav2"
    elif requested & {"ils", "localizer", "glideslope"}:
        if source in {"nav1", "nav2"}:
            nav_source = source
        else:
            nav_source = next(
                (
                    key
                    for key in ("nav1", "nav2")
                    if navigation.get(key, {}).get("horizontal_signal_valid") is True
                    or navigation.get(key, {}).get("vertical_signal_valid") is True
                ),
                "nav1",
            )
    elif "vor" in requested or "nav_receivers" in requested:
        nav_source = source if source in {"nav1", "nav2"} else "nav1"
    elif source in {"nav1", "nav2"}:
        nav_source = source
    elif source == "gps1":
        return _format_gps(navigation.get("gps1", {}), requested, lang=lang)

    if nav_source is None:
        return _unavailable("navigation source", "导航源", lang=lang) + "."
    return _format_nav_receiver(
        nav_source,
        navigation.get(nav_source, {}),
        requested,
        lang=lang,
    )


def build_navigation_trend(first: Any, latest: Any) -> dict[str, Any]:
    """Compare the active HSI indication without treating flagged needles as data."""

    first_context = build_navigation_context(first)
    latest_context = build_navigation_context(latest)
    first_source = first_context["hsi_source"].get("label")
    latest_source = latest_context["hsi_source"].get("label")
    source_changed = first_source != latest_source
    result: dict[str, Any] = {
        "source": latest_source,
        "source_changed": source_changed,
    }
    if latest_source not in HSI_SOURCE_LABELS.values():
        return result

    first_active = first_context.get(first_source, {}) if first_source else {}
    latest_active = latest_context.get(latest_source, {})
    first_station = first_active.get("station_id")
    latest_station = latest_active.get("station_id")
    station_changed = (
        not source_changed
        and (first_station is not None or latest_station is not None)
        and first_station != latest_station
    )
    result.update(
        {
            "station_id": latest_station,
            "station_changed": station_changed,
            "lateral_valid_first": first_active.get("horizontal_signal_valid"),
            "lateral_valid_latest": latest_active.get("horizontal_signal_valid"),
            "vertical_valid_first": (
                first_active.get("vertical_signal_valid")
                if first_source in {"nav1", "nav2"}
                else first_active.get("vertical_guidance_valid")
            ),
            "vertical_valid_latest": (
                latest_active.get("vertical_signal_valid")
                if latest_source in {"nav1", "nav2"}
                else latest_active.get("vertical_guidance_valid")
            ),
        }
    )
    result["lateral_valid_changed"] = (
        result["lateral_valid_first"] != result["lateral_valid_latest"]
    )
    result["vertical_valid_changed"] = (
        result["vertical_valid_first"] != result["vertical_valid_latest"]
    )
    comparable = not source_changed and not station_changed
    for axis, key in (
        ("lateral", "lateral_deviation_dots"),
        ("vertical", "vertical_deviation_dots"),
    ):
        first_valid = result[f"{axis}_valid_first"] is True
        latest_valid = result[f"{axis}_valid_latest"] is True
        first_value = first_active.get(key)
        latest_value = latest_active.get(key)
        if (
            comparable
            and first_valid
            and latest_valid
            and isinstance(first_value, (int, float))
            and isinstance(latest_value, (int, float))
        ):
            result[f"{axis}_first_dots"] = float(first_value)
            result[f"{axis}_latest_dots"] = float(latest_value)
            result[f"{axis}_delta_dots"] = float(latest_value) - float(first_value)
    return result
