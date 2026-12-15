from __future__ import annotations

import math
from typing import Any


# Array lengths follow installed equipment, not X-Plane's unused array slots.
SYSTEM_COUNTS = (
    ("engines", "sim/aircraft/engine/acf_num_engines", 8),
    ("batteries", "sim/aircraft/electrical/num_batteries", 8),
    ("generators", "sim/aircraft/electrical/num_generators", 8),
    ("buses", "sim/aircraft/electrical/num_buses", 6),
)
# group, field, DataRef, array length (None means scalar)
SYSTEM_CHANNELS = (
    ("engines", "running", "sim/flightmodel/engine/ENGN_running", "engines"),
    ("engines", "rpm", "sim/cockpit2/engine/indicators/engine_speed_rpm", "engines"),
    ("engines", "manifold_pressure_in_hg", "sim/cockpit2/engine/indicators/MPR_in_hg", "engines"),
    ("engines", "fuel_flow_kg_s", "sim/cockpit2/engine/indicators/fuel_flow_kg_sec", "engines"),
    ("engines", "fuel_pressure_psi", "sim/cockpit2/engine/indicators/fuel_pressure_psi", "engines"),
    ("engines", "oil_pressure_psi", "sim/cockpit2/engine/indicators/oil_pressure_psi", "engines"),
    ("engines", "oil_temperature_indicated", "sim/cockpit2/engine/indicators/oil_temperature_deg_C", "engines"),
    ("engines", "egt_indicated", "sim/cockpit2/engine/indicators/EGT_deg_C", "engines"),
    ("engines", "cht_indicated", "sim/cockpit2/engine/indicators/CHT_deg_C", "engines"),
    ("engines", "throttle_ratio", "sim/cockpit2/engine/actuators/throttle_ratio", "engines"),
    ("engines", "mixture_ratio", "sim/cockpit2/engine/actuators/mixture_ratio", "engines"),
    ("engines", "prop_ratio", "sim/cockpit2/engine/actuators/prop_ratio", "engines"),
    ("engines", "carb_heat_ratio", "sim/cockpit2/engine/actuators/carb_heat_ratio", "engines"),
    ("engines", "ignition_key", "sim/cockpit2/engine/actuators/ignition_key", "engines"),
    ("fuel", "quantity_kg_by_tank", "sim/cockpit2/fuel/fuel_quantity", 9),
    ("fuel", "tank_selector", "sim/cockpit2/fuel/fuel_tank_selector", None),
    ("fuel", "pump_on_by_tank", "sim/cockpit2/fuel/fuel_tank_pump_on", 9),
    ("electrical", "bus_volts", "sim/cockpit2/electrical/bus_volts", "buses"),
    ("electrical", "bus_load_amps", "sim/cockpit2/electrical/bus_load_amps", "buses"),
    ("electrical", "battery_on", "sim/cockpit2/electrical/battery_on", "batteries"),
    ("electrical", "generator_on", "sim/cockpit2/electrical/generator_on", "generators"),
    ("annunciators", "stall_warning", "sim/cockpit2/annunciators/stall_warning", None),
    ("annunciators", "low_voltage", "sim/cockpit2/annunciators/low_voltage", None),
    ("annunciators", "ice", "sim/cockpit2/annunciators/ice", None),
    ("annunciators", "oil_pressure_low", "sim/cockpit2/annunciators/oil_pressure_low", "engines"),
    ("annunciators", "fuel_pressure_low", "sim/cockpit2/annunciators/fuel_pressure_low", "engines"),
    ("annunciators", "engine_fires", "sim/cockpit2/annunciators/engine_fires", "engines"),
    ("anti_ice", "pitot_heat_on", "sim/cockpit2/ice/ice_pitot_heat_on_pilot", None),
    ("anti_ice", "inlet_heat_on", "sim/cockpit2/ice/ice_inlet_heat_on_per_engine", "engines"),
    ("anti_ice", "prop_heat_on", "sim/cockpit2/ice/ice_prop_heat_on_per_engine", "engines"),
    ("environment", "outside_air_temperature_c", "sim/weather/temperature_ambient_c", None),
)
SYSTEM_DREFS = tuple(x[1] for x in SYSTEM_COUNTS) + tuple(x[2] for x in SYSTEM_CHANNELS)


def _number(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value == -998:
        return None
    return round(float(value), 4)


def decode_aircraft_systems(rows, *, timestamp_s: float) -> dict[str, Any]:
    values = dict(zip(SYSTEM_DREFS, rows))
    counts = {}
    missing = []
    for name, dref, limit in SYSTEM_COUNTS:
        row = values.get(dref) or ()
        value = _number(row[0]) if row else None
        counts[name] = int(value) if value is not None and value.is_integer() and 0 <= value <= limit else None
        if counts[name] is None:
            missing.append("counts." + name)
    result = {
        "timestamp_s": timestamp_s,
        "counts": counts,
        # X-Plane documents these indicated temperatures as aircraft-dependent C/F.
        "indicated_temperature_unit": "aircraft_configured_C_or_F",
    }
    for group, name, dref, size in SYSTEM_CHANNELS:
        row = values.get(dref) or ()
        count = counts.get(size) if isinstance(size, str) else size
        if size is None:
            value = _number(row[0]) if row else None
        elif count is None:
            value = None
        else:
            value = [_number(row[i]) if i < len(row) else None for i in range(count)]
        result.setdefault(group, {})[name] = value
        if value is None or (isinstance(value, list) and any(x is None for x in value)):
            missing.append(group + "." + name)
    result["missing_fields"] = missing
    return result
