from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .schema import CanonicalSession, ChannelSpec, TimedVectorSample


class SessionLoadError(ValueError):
    pass


_CONTROL_ALIASES: dict[str, str] = {
    "pitch_input": "set_pitch_cmd",
    "roll_input": "set_roll_cmd",
    "rudder_input": "set_rudder_cmd",
    "throttle_1": "set_throttle",
    "flap_handle": "set_flaps",
    "speedbrake_handle": "set_speedbrake",
    "gear_handle": "set_gear",
    "parking_brake": "parkbrake",
    "parkbrake": "parkbrake",
    "left_toe_brake": "left_brake_ratio",
    "right_toe_brake": "right_brake_ratio",
    "pitch_trim": "elevator_trim_ratio",
    "roll_trim": "aileron_trim_ratio",
    "yaw_trim": "rudder_trim_ratio",
}

_STATE_ALIASES: dict[str, tuple[str, float, float]] = {
    "heading_deg": ("heading_true_deg", 1.0, 0.0),
    "elevation_m": ("altitude_msl_m", 1.0, 0.0),
    "ground_speed_mps": ("ground_speed_kts", 1.9438444924406, 0.0),
    "gear_deploy_ratio_1": ("gear_ratio", 1.0, 0.0),
    "wind_speed_kts": ("wind_speed_kt", 1.0, 0.0),
}


def _read_json(path: Path, *, required: bool) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise SessionLoadError(f"missing required file: {path.name}")
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SessionLoadError(f"invalid JSON file {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise SessionLoadError(f"{path.name} must contain a JSON object")
    return value


def _read_jsonl(path: Path, *, required: bool = False) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        if required:
            raise SessionLoadError(f"missing required file: {path.name}")
        return ()
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise SessionLoadError(
                        f"{path.name}:{line_number} must contain a JSON object"
                    )
                rows.append(value)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        if isinstance(exc, SessionLoadError):
            raise
        raise SessionLoadError(f"invalid JSONL file {path.name}: {exc}") from exc
    return tuple(rows)


def _channels(manifest: Mapping[str, Any], stream: str) -> tuple[ChannelSpec, ...]:
    raw_channels = manifest.get(f"{stream}_channels")
    declared_length = manifest.get(f"{stream}_vector_length")
    if not isinstance(raw_channels, list) or not raw_channels:
        raise SessionLoadError(f"manifest {stream}_channels must be a non-empty array")
    if not isinstance(declared_length, int) or isinstance(declared_length, bool):
        raise SessionLoadError(f"manifest {stream}_vector_length must be an integer")
    if declared_length != len(raw_channels):
        raise SessionLoadError(f"manifest {stream}_vector_length does not match channels")

    by_index: dict[int, ChannelSpec] = {}
    canonical_names: set[str] = set()
    for raw in raw_channels:
        if not isinstance(raw, dict):
            raise SessionLoadError(f"manifest {stream}_channels entries must be objects")
        index = raw.get("index")
        original_name = raw.get("name")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise SessionLoadError(f"manifest {stream} channel index is invalid")
        if not isinstance(original_name, str) or not original_name:
            raise SessionLoadError(f"manifest {stream} channel name is invalid")
        if stream == "control":
            name = _CONTROL_ALIASES.get(original_name, original_name)
            raw_range = raw.get("raw")
            normalization = raw.get("normalization")
            if not isinstance(raw_range, dict) or not isinstance(normalization, dict):
                raise SessionLoadError(
                    f"manifest control channel {original_name} lacks raw/normalization"
                )
            try:
                raw_min = float(raw_range["min"])
                raw_max = float(raw_range["max"])
                output_min = float(normalization["output_min"])
                output_max = float(normalization["output_max"])
            except (KeyError, TypeError, ValueError) as exc:
                raise SessionLoadError(
                    f"manifest control channel {original_name} has invalid normalization"
                ) from exc
            if not all(math.isfinite(value) for value in (raw_min, raw_max, output_min, output_max)):
                raise SessionLoadError(
                    f"manifest control channel {original_name} has non-finite normalization"
                )
            if raw_min >= raw_max or output_min >= output_max:
                raise SessionLoadError(
                    f"manifest control channel {original_name} has invalid normalization range"
                )
            invert = normalization.get("invert", False)
            if not isinstance(invert, bool):
                raise SessionLoadError(
                    f"manifest control channel {original_name} invert must be boolean"
                )
            span_scale = (output_max - output_min) / (raw_max - raw_min)
            if invert:
                scale = -span_scale
                offset = output_max - raw_min * scale
            else:
                scale = span_scale
                offset = output_min - raw_min * scale
        else:
            name, scale, offset = _STATE_ALIASES.get(
                original_name, (original_name, 1.0, 0.0)
            )
        if index in by_index:
            raise SessionLoadError(f"duplicate {stream} channel index {index}")
        if name in canonical_names:
            raise SessionLoadError(f"duplicate canonical {stream} channel name {name}")
        canonical_names.add(name)
        by_index[index] = ChannelSpec(
            index=index,
            name=name,
            kind=str(raw.get("kind") or "continuous"),
            required=bool(raw.get("required", False)),
            source=raw.get("selected_source") if isinstance(raw.get("selected_source"), str) else None,
            original_name=original_name,
            scale=scale,
            offset=offset,
            metadata=dict(raw),
        )
    expected = set(range(declared_length))
    if set(by_index) != expected:
        raise SessionLoadError(f"manifest {stream} channel indexes must be contiguous")
    return tuple(by_index[index] for index in range(declared_length))


def _vector_samples(
    rows: Iterable[Mapping[str, Any]],
    channels: tuple[ChannelSpec, ...],
    *,
    vector_key: str,
    stream: str,
    require_valid_mask: bool = False,
) -> tuple[TimedVectorSample, ...]:
    result: list[TimedVectorSample] = []
    for row_number, row in enumerate(rows, start=1):
        elapsed_us = row.get("elapsed_us")
        vector = row.get(vector_key)
        if not isinstance(elapsed_us, int) or isinstance(elapsed_us, bool) or elapsed_us < 0:
            raise SessionLoadError(f"{stream} row {row_number} has invalid elapsed_us")
        if not isinstance(vector, list) or len(vector) != len(channels):
            raise SessionLoadError(f"{stream} row {row_number} has wrong vector length")
        values = np.empty(len(channels), dtype=np.float64)
        valid = np.ones(len(channels), dtype=np.bool_)
        raw_valid = row.get("valid")
        if require_valid_mask and raw_valid is None:
            raise SessionLoadError(f"{stream} row {row_number} is missing valid mask")
        if raw_valid is not None:
            if not isinstance(raw_valid, list) or len(raw_valid) != len(channels):
                raise SessionLoadError(f"{stream} row {row_number} has wrong valid length")
            valid[:] = [flag is True for flag in raw_valid]
        for column, (raw_value, channel) in enumerate(zip(vector, channels)):
            if not isinstance(raw_value, (int, float)) or isinstance(raw_value, bool):
                raise SessionLoadError(f"{stream} row {row_number} has a non-numeric value")
            value = float(raw_value)
            finite = math.isfinite(value)
            valid[column] = bool(valid[column] and finite)
            values[column] = value * channel.scale + channel.offset if finite else np.nan
        seq = row.get("seq", row_number - 1)
        t_ms = row.get("t_ms")
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise SessionLoadError(f"{stream} row {row_number} has invalid seq")
        if t_ms is not None and (not isinstance(t_ms, int) or isinstance(t_ms, bool)):
            raise SessionLoadError(f"{stream} row {row_number} has invalid t_ms")
        result.append(
            TimedVectorSample(
                seq=seq,
                elapsed_us=elapsed_us,
                t_ms=t_ms,
                values=values,
                valid=valid,
            )
        )
    return tuple(result)


def _load_annotations(session_dir: Path) -> tuple[dict[str, Any], ...]:
    root = session_dir / ".copilot-annotations"
    if not root.is_dir():
        return ()
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("annotations.json"), key=lambda value: value.as_posix()):
        record = _read_json(path, required=True)
        record = dict(record)
        record.setdefault("_sidecar_path", str(path.relative_to(session_dir)))
        records.append(record)
    return tuple(records)


def load_canonical_session(session_dir: str | Path) -> CanonicalSession:
    root = Path(session_dir).expanduser().resolve()
    if not root.is_dir():
        raise SessionLoadError(f"session directory does not exist: {root}")
    manifest = _read_json(root / "manifest.json", required=True)
    if manifest.get("schema_version") != 1:
        raise SessionLoadError("unsupported manifest schema_version")
    plugin = manifest.get("plugin")
    if not isinstance(plugin, dict) or plugin.get("name") != "Co-Pilot Adaptive Data Collector":
        raise SessionLoadError("manifest was not produced by the adaptive collector")
    if manifest.get("control_semantics") != "profile_ordered_raw_inputs":
        raise SessionLoadError("unsupported control_semantics")
    state_semantics = manifest.get("state_semantics")
    if state_semantics != "profile_ordered_numeric_with_validity_mask":
        raise SessionLoadError("unsupported state_semantics")
    summary = _read_json(root / "session_summary.json", required=False)
    setup = _read_json(root / "session_setup_snapshot.json", required=False)
    control_channels = _channels(manifest, "control")
    state_channels = _channels(manifest, "state")
    control_rows = _read_jsonl(root / "controls.jsonl", required=True)
    state_rows = _read_jsonl(root / "states.jsonl", required=True)
    controls = _vector_samples(
        control_rows, control_channels, vector_key="u", stream="control"
    )
    states = _vector_samples(
        state_rows,
        state_channels,
        vector_key="x",
        stream="state",
        require_valid_mask=True,
    )
    session_id = manifest.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        session_id = root.name
    metadata = {
        "mode": manifest.get("mode"),
        "profile": manifest.get("profile", {}),
        "aircraft": manifest.get("aircraft", {}),
        "site": manifest.get("site", {}),
        "setup": setup,
        "video_manifest": _read_json(root / "video_manifest.json", required=False),
        "audio_manifest": _read_json(root / "audio_manifest.json", required=False),
    }
    return CanonicalSession(
        session_dir=root,
        session_id=session_id,
        manifest=manifest,
        summary=summary,
        setup=setup,
        control_channels=control_channels,
        state_channels=state_channels,
        controls=controls,
        states=states,
        instructor_marks=_read_jsonl(root / "instructor_marks.jsonl"),
        annotations=_load_annotations(root),
        transcript=_read_jsonl(root / "transcript.jsonl"),
        metadata=metadata,
    )
