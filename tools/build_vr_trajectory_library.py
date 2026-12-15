"""Segment VR collector recordings, preserving full state/control observations."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict, dataclass
import filecmp
import html
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_core.live_state_summary import LIVE_FIELDS, build_live_summary
from tools.replay_visual_session import ReplayConfig, build_trajectory, write_csv


CONTROL_ALIASES = {"set_pitch_cmd": "pitch_input", "set_roll_cmd": "roll_input",
                   "set_rudder_cmd": "rudder_input", "set_throttle": "throttle_1",
                   "set_speedbrake": "speedbrake_handle", "set_flaps": "flap_handle",
                   "set_gear": "gear_handle", "parkbrake": "parking_brake"}


@dataclass(frozen=True)
class Config:
    gap_s: float = 1.0
    idle_min_s: float = 60.0
    context_s: float = 5.0
    min_clip_s: float = 5.0
    main_clip_s: float = 30.0
    control_max_age_s: float = 0.5
    ground_motion_mps: float = 1.0
    phase_dwell_s: float = 2.0
    summary_step_s: float = 1.0
    review_roll_deg: float = 60.0
    review_pitch_deg: float = 45.0


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_stream(path, channels, key):
    rows, quality = [], {"truncated_tail_rows": 0, "rows": 0}
    if not path.exists():
        return rows, quality
    width = len(channels)
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or key not in row or "elapsed_us" not in row or "seq" not in row:
                    raise ValueError("Incomplete row")
                if len(row[key]) != width or ("valid" in row and len(row["valid"]) != width):
                    raise ValueError("Vector width mismatch")
            except ValueError:
                if any(rest.strip() for rest in f):
                    raise ValueError(f"Invalid middle JSON record: {path.name}:{number}") from None
                quality["truncated_tail_rows"] += 1
                break
            if rows and (row["elapsed_us"] <= rows[-1]["elapsed_us"] or row["seq"] <= rows[-1]["seq"]):
                raise ValueError(f"Non-increasing sequence or clock: {path.name}:{number}")
            rows.append(row)
    quality["rows"] = len(rows)
    return rows, quality


def columns(rows, channels, key):
    values = np.asarray([r[key] for r in rows], dtype=float).reshape(len(rows), len(channels))
    valid = np.asarray([r.get("valid", [True] * len(channels)) for r in rows], dtype=bool).reshape(values.shape)
    values[~valid | ~np.isfinite(values)] = np.nan
    return {c["name"]: values[:, c["index"]] for c in channels}


def alias_controls(data):
    for old, canonical in CONTROL_ALIASES.items():
        if old in data and canonical not in data:
            data[canonical] = data[old]
    return data


def groups(labels):
    if not len(labels):
        return
    a = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[a]:
            yield a, i, labels[a]
            a = i
    yield a, len(labels), labels[a]


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def interval(points, a, b, reason):
    return {"start_index": a, "end_index": b, "reason": reason,
            "source_start_s": points[a]["t_s"], "source_end_s": points[b - 1]["t_s"],
            "source_start_seq": points[a]["seq"], "source_end_seq": points[b - 1]["seq"],
            "duration_s": points[b - 1]["t_s"] - points[a]["t_s"], "rows": b - a}


def control_activity(times, controls, channels, c):
    """Ignore small hardware jitter; detect change against a one-second-old sample."""
    if not controls:
        return np.zeros(len(times), dtype=bool)
    ct = np.array([r["elapsed_us"] / 1e6 for r in controls])
    data = alias_controls(columns(controls, channels, "u"))
    old = np.maximum(0, np.searchsorted(ct, ct - 1, side="right") - 1)
    active = np.zeros(len(ct), dtype=bool)
    thresholds = {"pitch_input": .05, "roll_input": .05, "rudder_input": .05,
                  "throttle_1": .03, "mixture_1": .03, "flap_handle": .02,
                  "parking_brake": .1, "pitch_trim": .02, "roll_trim": .02, "yaw_trim": .02,
                  "left_toe_brake": .05, "right_toe_brake": .05}
    for name, tolerance in thresholds.items():
        if name in data:
            active |= np.abs(data[name] - data[name][old]) > tolerance
    hits = ct[active]
    if not len(hits):
        return np.zeros(len(times), dtype=bool)
    # Context on both sides is for offline segmentation, not a causal predictor.
    return np.searchsorted(hits, times + c.context_s, side="right") > np.searchsorted(hits, times - c.context_s)


def segment(points, sd, controls, channels, c):
    times = np.array([p["t_s"] for p in points])
    zeros = np.zeros(len(points))
    blocked = np.full(len(points), "", dtype=object)
    blocked[sd.get("sim_paused", zeros) > .5] = "simulator_paused"
    blocked[sd.get("sim_in_replay", zeros) > .5] = "simulator_replay"
    blocks = np.zeros(len(points), dtype=int)
    reasons = {0: "source_start"}
    for i in range(1, len(points)):
        why = []
        if points[i]["segment"] != points[i - 1]["segment"]:
            why.append("source_discontinuity")
        if blocked[i] != blocked[i - 1]:
            why.append("pause_or_replay_boundary")
        for key in ("sim_running_time_s", "flight_time_s"):
            if key in sd and sd[key][i] < sd[key][i - 1] - .5:
                why.append("simulation_clock_reset")
                break
        blocks[i] = blocks[i - 1] + bool(why)
        if why:
            reasons[int(blocks[i])] = "+".join(why)
    for p, block in zip(points, blocks):
        p["segment"] = int(block)
    activity = control_activity(times, controls, channels, c)
    for name in ("hsi_source_select", "nav1_active_frequency_10hz", "nav2_active_frequency_10hz",
                 "adf1_active_frequency_khz", "nav1_course_deg_mag", "nav2_course_deg_mag"):
        if name in sd:
            activity |= np.r_[False, np.abs(np.diff(sd[name])) > .5]
    gs = sd.get("ground_speed_mps", np.array([p["ground_speed_kts_est"] or 0 for p in points]) / (3600 / 1852))
    airborne = (sd.get("on_ground", np.ones(len(points))) < .5) & (sd.get("agl_m", zeros) > 2)
    moving = (gs > c.ground_motion_mps) | np.array([p["motion"] == "moving" for p in points]) | airborne
    eligible, excluded = [], []
    for a, b, block in groups(blocks):
        if blocked[a]:
            excluded.append(interval(points, a, b, str(blocked[a])))
            continue
        keep = np.ones(b - a, dtype=bool)
        inactive = ~(moving[a:b] | activity[a:b])
        for x, y, idle in groups(inactive):
            if not idle or times[a + y - 1] - times[a + x] < c.idle_min_s:
                continue
            left = a + x if x == 0 else np.searchsorted(times, times[a + x] + c.context_s)
            right = a + y if y == b - a else np.searchsorted(times, times[a + y - 1] - c.context_s, side="right")
            keep[left - a:right - a] = False
        for x, y, retained in groups(keep):
            start, end = a + x, a + y
            if not retained:
                excluded.append(interval(points, start, end, "long_idle_no_motion_or_control_activity"))
                continue
            duration = times[end - 1] - times[start]
            if duration < c.min_clip_s:
                excluded.append(interval(points, start, end, "fragment_under_5s"))
            elif not np.any(moving[start:end] | activity[start:end]):
                excluded.append(interval(points, start, end, "no_motion_or_control_activity"))
            else:
                item = interval(points, start, end, "retained")
                item["start_reason"] = reasons[int(block)] if start == a else "after_long_idle"
                item["end_reason"] = "source_end_or_discontinuity" if end == b else "before_long_idle"
                eligible.append(item)
    slices = sorted(eligible + excluded, key=lambda r: r["start_index"])
    assert slices[0]["start_index"] == 0 and slices[-1]["end_index"] == len(points)
    assert all(a["end_index"] == b["start_index"] for a, b in zip(slices, slices[1:]))
    return eligible, excluded


def label_phases(times, sd, c):
    n = len(times)
    label = np.full(n, "motion_unclassified", dtype=object)
    gs = sd.get("ground_speed_mps", sd["ground_speed_kts_est"] / (3600 / 1852))
    ground = sd.get("on_ground", np.full(n, np.nan))
    agl = sd.get("agl_m", np.full(n, np.nan))
    label[ground >= .5] = "ground_operations"
    label[(ground >= .5) & (gs >= c.ground_motion_mps)] = "ground_motion"
    label[(ground < .5) & (agl > 2)] = "airborne"
    if not np.isfinite(ground).any() and np.ptp(sd["elevation_m"]) > 15:
        label[(gs > 10) & (sd.get("airspeed_kts", np.zeros(n)) > 40)] = "airborne_inferred"
    # Offline short-run cleanup, never across a continuity cut.
    for a, b, value in list(groups(label)):
        if a and times[b - 1] - times[a] < c.phase_dwell_s:
            label[a:b] = label[a - 1]
    phases = [{"label": str(v), "source_start_s": float(times[a]), "source_end_s": float(times[b - 1]),
               "duration_s": float(times[b - 1] - times[a]), "rows": b - a} for a, b, v in groups(label)]
    takeoffs = []
    for a, b, value in groups(label):
        if value != "airborne" or a == 0 or times[b - 1] - times[a] < 5 or label[a - 1] != "ground_motion":
            continue
        start = a - 1
        while start > 0 and label[start - 1] == "ground_motion" and times[a] - times[start] < 60:
            start -= 1
        if times[a] - times[start] >= 5 and gs[a - 1] - gs[start] >= 5:
            takeoffs.append({"ground_start_s": float(times[start]), "liftoff_observed_s": float(times[a]),
                             "initial_airborne_end_s": float(min(times[b - 1], times[a] + 15)),
                             "status": "kinematic_takeoff_candidate_not_instructor_label"})
    labels = set(label)
    category = ("takeoff_and_airborne" if takeoffs else "airborne" if "airborne" in labels else
                "airborne_inferred" if "airborne_inferred" in labels else "ground_motion" if "ground_motion" in labels
                else "ground_operations" if "ground_operations" in labels else "motion_unclassified")
    return label, phases, takeoffs, category


def plot(points, clips, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(12, 7), sharex=True, layout="constrained")
    t = np.array([p["t_s"] / 60 for p in points])
    for a, b, _ in groups([p["segment"] for p in points]):
        for ax, key, label in zip(axes, ("elevation_m", "airspeed_kts", "roll_deg", "control_throttle_1"),
                                  ("Geometric altitude (m)", "Indicated airspeed (kt)", "Roll (deg)", "Throttle input")):
            ax.plot(t[a:b], [p.get(key) for p in points[a:b]], lw=.7)
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
    for i, clip in enumerate(clips, 1):
        for ax in axes:
            ax.axvspan(clip["source_start_s"] / 60, clip["source_end_s"] / 60, color="#169c81", alpha=.15)
        axes[0].text((clip["source_start_s"] + clip["source_end_s"]) / 120, .95, str(i),
                     transform=axes[0].get_xaxis_transform(), ha="center", va="top", fontsize=8)
    axes[-1].set_xlabel("Source session elapsed time (min)")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def export_clip(source, out, folder, item, points, states, controls, manifest, c):
    a, b = item["start_index"], item["end_index"]
    chosen = points[a:b]
    seqs = {p["seq"] for p in chosen}
    sr = [r for r in states if r["seq"] in seqs]
    start, end = chosen[0]["t_s"], chosen[-1]["t_s"]
    cr = [r for r in controls if start <= r["elapsed_us"] / 1e6 <= end]
    st = np.array([r["elapsed_us"] / 1e6 for r in sr])
    ct = np.array([r["elapsed_us"] / 1e6 for r in cr])
    sd = columns(sr, manifest["state_channels"], "x")
    sd["ground_speed_kts_est"] = np.array([p["ground_speed_kts_est"] for p in chosen], dtype=float)
    cd = columns(cr, manifest["control_channels"], "u")
    matched = np.searchsorted(ct, st, side="right") - 1
    age = st - ct[np.maximum(0, matched)] if len(ct) else np.full(len(st), np.inf)
    paired = (matched >= 0) & (age <= c.control_max_age_s)
    labels, phases, takeoffs, category = label_phases(st, sd, c)
    bad_controls = {}
    for ch in manifest["control_channels"]:
        v, limits = cd[ch["name"]], ch.get("raw", {})
        bad = ~np.isfinite(v) | (v < limits.get("min", -math.inf) - 1e-6) | (v > limits.get("max", math.inf) + 1e-6)
        if bad.any():
            bad_controls[ch["name"]] = int(bad.sum())
        v[bad] = np.nan
    alias_controls(cd)
    rows, snapshots = [], []
    for i, p in enumerate(chosen):
        row = {**p, "clip_elapsed_s": p["t_s"] - start, "phase_candidate": str(labels[i])}
        row.update({k: finite(v[i]) for k, v in sd.items()})
        if row["clip_elapsed_s"] < 6:
            for key in ("vertical_speed_fpm_est", "ground_speed_kts_est", "turn_rate_deg_s_est"):
                row[key] = None
            for key in ("motion", "vertical_motion", "turn", "bank"):
                row[key] = "unknown"
        row.update({"control_" + k: finite(v[matched[i]]) if paired[i] else None for k, v in cd.items()})
        row["control_source_seq"] = cr[matched[i]]["seq"] if paired[i] else None
        row["control_age_s"] = float(age[i]) if paired[i] else None
        row["core_control_pair_valid"] = bool(paired[i] and all(row.get("control_" + k) is not None
                                                   for k in ("pitch_input", "roll_input", "rudder_input", "throttle_1")))
        values = {name: row.get(name) for name in LIVE_FIELDS}
        values["ground_speed_kts"] = row.get("ground_speed_mps") * (3600 / 1852) if row.get("ground_speed_mps") is not None else None
        values["throttle_cmd"] = row.get("control_throttle_1")
        if values["airspeed_kts"] is not None and values["airspeed_kts"] < 0:
            values["airspeed_kts"] = None
        snapshots.append(SimpleNamespace(timestamp_s=p["t_s"], **values))
        rows.append(row)
    folder.mkdir(parents=True)
    for filename, raw in (("states.jsonl", sr), ("controls.jsonl", cr)):
        with (folder / filename).open("w", encoding="utf-8") as f:
            for r in raw:
                f.write(json.dumps(r, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
    write_csv(folder / "trajectory.csv", rows)
    write_csv(folder / "phase_intervals.csv", phases)
    window, next_time, summary_count = deque(), start, 0
    with (folder / "summaries.jsonl").open("w", encoding="utf-8") as f:
        for i, snap in enumerate(snapshots):
            window.append(snap)
            while window[0].timestamp_s < snap.timestamp_s - 30:
                window.popleft()
            if snap.timestamp_s < next_time and i != len(snapshots) - 1:
                continue
            next_time = snap.timestamp_s + c.summary_step_s
            evidence = build_live_summary(list(window))
            evidence.update(source="vr_collector", time_basis="source acquisition seconds; signal offsets relative to end_timestamp_s")
            frame = {"clip_id": folder.name, "t_s": snap.timestamp_s, "seq": sr[i]["seq"],
                     "clip_elapsed_s": snap.timestamp_s - start, "phase_candidate": str(labels[i]),
                     "temporal_evidence": evidence}
            f.write(json.dumps(frame, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
            summary_count += 1
    flags = []
    if not manifest.get("complete"):
        flags.append("source_not_finalized")
    if "on_ground" not in sd:
        flags.append("ground_air_boundary_not_observed")
    if bad_controls:
        flags.append("control_values_outside_profile_range_masked_in_csv_only")
    if any(v < 0 for v in sd.get("airspeed_kts", [])):
        flags.append("negative_ias_masked_in_summaries_only")
    if item["duration_s"] < c.main_clip_s:
        flags.append("short_fragment_under_30s")
    if not paired.all():
        flags.append("control_pair_missing_or_stale")
    if np.max(np.abs(sd["roll_deg"])) >= c.review_roll_deg or np.max(np.abs(sd["pitch_deg"])) >= c.review_pitch_deg:
        flags.append("extreme_attitude_requires_review")
    record = {**item, "clip_id": folder.name, "session_id": source.name, "source_directory": str(source),
              "subject_id": None, "category": category, "tier": "main" if item["duration_s"] >= c.main_clip_s else "short_supplement",
              "boundary_status": "observation_boundary_not_student_label", "review_flags": flags,
              "phase_intervals": phases, "takeoff_candidates": takeoffs, "state_rows": len(sr), "control_rows": len(cr),
              "control_pair_fraction": float(paired.mean()),
              "core_control_pair_fraction": sum(r["core_control_pair_valid"] for r in rows) / len(rows),
              "invalid_control_samples_by_channel": bad_controls, "summary_rows": summary_count,
              "altitude_min_m": float(np.min(sd["elevation_m"])), "altitude_max_m": float(np.max(sd["elevation_m"])),
              "max_abs_roll_deg": float(np.max(np.abs(sd["roll_deg"]))),
              "max_abs_pitch_deg": float(np.max(np.abs(sd["pitch_deg"]))),
              "source_state_hz": (len(sr) - 1) / item["duration_s"],
              "trajectory_file": (folder / "trajectory.csv").relative_to(out).as_posix(),
              "summary_file": (folder / "summaries.jsonl").relative_to(out).as_posix(),
              "state_file": (folder / "states.jsonl").relative_to(out).as_posix(),
              "control_file": (folder / "controls.jsonl").relative_to(out).as_posix(),
              "media": {"source_directory": str(source), "copied": False,
                        "video_alignment": "unverified; do not assume wall-time equals video playback time",
                        "audio_alignment": "use source audio_timing.jsonl; no audio offset guessed"}}
    save(folder / "metadata.json", record)
    assert len(sr) == item["rows"]
    assert np.all(np.diff(st) <= c.gap_s + 1e-9)
    assert all(r.get("sim_paused", 0) in (None, 0) and r.get("sim_in_replay", 0) in (None, 0) for r in rows)
    assert all(not paired[i] or ct[matched[i]] <= st[i] for i in range(len(st)))
    return record


def process(source, out, c):
    m = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    states, sq = load_stream(source / "states.jsonl", m["state_channels"], "x")
    controls, cq = load_stream(source / "controls.jsonl", m["control_channels"], "u")
    if not states:
        raise ValueError("No complete state records")
    sd = columns(states, m["state_channels"], "x")
    points, boundaries = build_trajectory(states, m["state_channels"], ReplayConfig(gap_s=c.gap_s))
    if not points:
        raise ValueError("No valid pose observations")
    original_index = {r["seq"]: i for i, r in enumerate(states)}
    selected = [original_index[p["seq"]] for p in points]
    sd = {name: values[selected] for name, values in sd.items()}
    clips, excluded = segment(points, sd, controls, m["control_channels"], c)
    dest = out / "sessions" / source.name
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "source_manifest.json", m)
    ct = np.array([r["elapsed_us"] / 1e6 for r in controls])
    throttle_index = next((ch["index"] for ch in m["control_channels"] if ch["name"] in ("throttle_1", "set_throttle")), None)
    airspeeds = sd.get("airspeed_kts", np.full(len(points), np.nan))
    for i, p in enumerate(points):
        p["airspeed_kts"] = finite(airspeeds[i])
        j = int(np.searchsorted(ct, p["t_s"], side="right")) - 1
        p["control_throttle_1"] = controls[j]["u"][throttle_index] if throttle_index is not None and j >= 0 and p["t_s"] - ct[j] <= c.control_max_age_s else None
    result = {"session_id": source.name, "source_directory": str(source), "status": "processed",
              "aircraft": m.get("aircraft"), "plugin": m.get("plugin"), "quality": {"states": sq, "controls": cq},
              "recorded_duration_s": points[-1]["t_s"] - points[0]["t_s"], "valid_pose_rows": len(points),
              "invalid_pose_rows": len(states) - len(points), "boundaries": boundaries, "excluded": excluded, "clips": []}
    for i, item in enumerate(clips, 1):
        folder = dest / f"{source.name.removesuffix('.partial')}-clip-{i:03d}"
        result["clips"].append(export_clip(source, out, folder, item, points, states, controls, m, c))
    result["retained_duration_s"] = sum(r["duration_s"] for r in result["clips"])
    result["retained_rows"] = sum(r["rows"] for r in result["clips"])
    assert result["retained_rows"] + sum(r["rows"] for r in excluded) == len(points)
    if clips:
        plot(points, result["clips"], dest / "overview.png", source.name + " | Retained intervals shaded")
        result["overview_file"] = (dest / "overview.png").relative_to(out).as_posix()
    save(dest / "segmentation.json", result)
    return result


def index(out, library):
    clips = [c for s in library["sessions"] for c in s.get("clips", [])]
    catalog = [{k: c[k] for k in ("clip_id", "session_id", "category", "tier", "source_start_s", "source_end_s",
               "duration_s", "rows", "control_rows", "core_control_pair_fraction", "source_state_hz", "trajectory_file",
               "summary_file", "state_file", "control_file")} | {"review_flags": ";".join(c["review_flags"])} for c in clips]
    if catalog:
        write_csv(out / "catalog.csv", catalog)
    excluded = [{"session_id": s["session_id"], **r} for s in library["sessions"] for r in s.get("excluded", [])]
    if excluded:
        write_csv(out / "excluded_intervals.csv", excluded)
    write_csv(out / "session_inventory.csv", [{"session_id": s["session_id"], "status": s["status"],
              "source_directory": s["source_directory"], "clip_count": len(s.get("clips", [])),
              "retained_duration_s": s.get("retained_duration_s", 0), "reason": s.get("reason", "")}
             for s in library["sessions"]])
    e, sections = html.escape, []
    for s in library["sessions"]:
        if not s.get("clips"):
            continue
        table = "".join(f"<tr><td>{e(c['clip_id'])}</td><td>{e(c['category'])}</td>"
                        f"<td>{c['source_start_s']/60:.2f} - {c['source_end_s']/60:.2f}</td><td>{c['duration_s']/60:.2f}</td>"
                        f"<td>{100*c['core_control_pair_fraction']:.1f}%</td><td>{e('; '.join(c['review_flags']))}</td>"
                        f"<td><a href='{c['trajectory_file']}'>CSV</a> | <a href='{c['summary_file']}'>Summary</a> | "
                        f"<a href='{c['state_file']}'>States</a> | <a href='{c['control_file']}'>Controls</a> | "
                        f"<a href='{c['trajectory_file'].replace('trajectory.csv','metadata.json')}'>Metadata</a></td></tr>" for c in s["clips"])
        sections.append(f"<section><h2>{e(s['session_id'])}</h2><img loading='lazy' src='{s['overview_file']}' alt='Session trajectory overview'>"
                        f"<div class='scroll'><table><thead><tr><th>Clip</th><th>Category</th><th>Source min</th><th>Duration min</th><th>Core control pairs</th><th>Flags</th><th>Files</th></tr></thead><tbody>{table}</tbody></table></div></section>")
    (out / "index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VR Trajectory Library</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#fafbf9;color:#24343e;font:14px/1.6 Arial,sans-serif;letter-spacing:0}}main{{max-width:1400px;margin:auto;padding:24px}}h1{{font-size:28px}}h2{{font-size:20px}}section{{padding:20px 0;border-top:1px solid #cdd8dd}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #dce3e6}}a{{color:#167d78}}.scroll{{overflow-x:auto}}td:first-child{{min-width:220px}}td:last-child{{min-width:240px}}</style>
<main><h1>VR Trajectory Library</h1><p>{len(clips)} clips / {library['retained_duration_s']/3600:.2f} retained hours</p>
<p>Full recorded state/control channels; original acquisition clocks and validity masks retained. Candidate phases are not instructor labels.</p>
<p>Ground operations are separated from ground movement and airborne trajectories. Video playback alignment is not assumed.</p>
<p><a href="catalog.csv">Clip catalog</a> | <a href="session_inventory.csv">All sessions</a> | <a href="excluded_intervals.csv">Excluded intervals</a> | <a href="library.json">Rules and provenance</a></p>{''.join(sections)}</main></html>""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", action="append", help="Process selected session IDs before the batch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source, out, c = args.source.resolve(), args.output.resolve(), Config()
    if out == source or out.is_relative_to(source):
        parser.error("Output must be outside original recordings")
    if out.exists() and not args.resume:
        parser.error("Use a new output directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((out / "library.json").read_text("utf-8")) if (out / "library.json").exists() else None
    if old and (old["source_root"] != str(source) or old["segmentation_config"] != asdict(c)):
        parser.error("Resume source/config differs from existing library")
    results = {s["source_directory"]: s for s in old["sessions"]} if old else {}
    seen, duplicates = {}, []
    for path in sorted(p.parent for p in source.rglob("manifest.json")):
        key = path.name.removesuffix(".partial")
        if key in seen:
            same = all((path / f).is_file() and (seen[key] / f).is_file() and
                       filecmp.cmp(path / f, seen[key] / f, shallow=False) for f in ("states.jsonl", "controls.jsonl"))
            if not same:
                raise ValueError(f"Conflicting duplicate session ID: {key}")
            duplicates.append({"session_id": key, "kept": str(seen[key]), "duplicate": str(path)})
            continue
        seen[key] = path
    paths = [p for key, p in seen.items() if not args.session or key in args.session]
    for i, path in enumerate(paths, 1):
        if str(path) in results:
            continue
        print(f"[{i}/{len(paths)}] {path.name}", flush=True)
        try:
            result = process(path, out, c)
        except (ValueError, KeyError, OSError) as exc:
            result = {"session_id": path.name, "source_directory": str(path), "status": "quarantined",
                      "reason": str(exc), "clips": [], "retained_duration_s": 0}
        results[str(path)] = result
        print(f"  {result['status']}: {len(result['clips'])} clips, {result['retained_duration_s']/60:.2f} min", flush=True)
    sessions = sorted(results.values(), key=lambda s: s["source_directory"])
    clips = [c for s in sessions for c in s["clips"]]
    library = {"schema_version": 2, "source_root": str(source), "source_profile": "vr_full_state_control",
               "segmentation_config": asdict(c), "duplicates": duplicates, "sessions": sessions,
               "clip_count": len(clips), "retained_duration_s": sum(c["duration_s"] for c in clips),
               "categories": dict(Counter(c["category"] for c in clips)),
               "semantics": {"phases": "Offline kinematic candidates, not expert task/quality labels.",
                 "timestamps": "Unmodified acquisition elapsed_us/seq; no resampling or interpolation.",
                 "pairing": "Latest control at or before each state, maximum age 0.5s, within clip only.",
                 "cleaning": "Raw slices unchanged. Invalid controls become null in CSV; negative IAS null only in summaries.",
                 "control_aliases": CONTROL_ALIASES,
                 "instruments": "All recorded navigation/system channels remain in raw files and CSV; numeric validity does not imply a received nav signal.",
                 "summaries": "Production build_live_summary, 10/30s windows; no history across clip boundaries.",
                 "media": "Referenced only, not copied, cut or realigned.",
                 "tiers": "Main >=30s; useful 5-30s fragments separately flagged, shorter fragments indexed as exclusions."}}
    save(out / "library.json", library)
    index(out, library)
    print(json.dumps({k: library[k] for k in ("clip_count", "retained_duration_s", "categories")}, ensure_ascii=True))


if __name__ == "__main__":
    main()
