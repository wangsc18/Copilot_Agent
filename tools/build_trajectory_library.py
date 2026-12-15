"""Build a pose trajectory library without modifying collector sessions.

Cuts identify observation boundaries, not students or instructor-labelled flights.
Long static spans may be waiting, simulator pause, or a frozen visual feed.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
import html
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.replay_visual_session import (
    POSE_FIELDS, SOURCES, ReplayConfig, build_trajectory, distance_m, replay, write_csv,
)


@dataclass(frozen=True)
class LibraryConfig:
    idle_min_s: float = 60.0
    idle_radius_m: float = 15.0
    idle_height_range_m: float = 3.0
    idle_attitude_range_deg: float = 2.0
    idle_heading_range_deg: float = 5.0
    context_s: float = 5.0
    min_clip_s: float = 30.0
    min_moving_s: float = 10.0
    long_clip_review_s: float = 2700.0


def pose_records(path: Path, channels: list[dict], quality: dict):
    """Project while streaming: six-hour sessions need not retain 100D raw rows."""
    indices = {c["name"]: c["index"] for c in channels}
    selected = [indices[name] for name in POSE_FIELDS]
    quality.update({"complete_state_rows": 0, "truncated_tail_rows": 0,
                    "source_channel_count": len(channels)})
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n") or any(rest.strip() for rest in handle):
                    raise ValueError(f"Invalid middle record: {path.name}:{number}") from None
                quality["truncated_tail_rows"] += 1
                break
            values, valid = row["x"], row.get("valid", [True] * len(channels))
            if len(values) != len(channels) or len(valid) != len(channels):
                raise ValueError(f"Wrong vector width at line {number}")
            quality["complete_state_rows"] += 1
            yield {"seq": row["seq"], "elapsed_us": row["elapsed_us"],
                   "x": [values[i] for i in selected], "valid": [valid[i] for i in selected]}


def runs(points: list[dict], predicate):
    start = None
    for i, point in enumerate(points):
        if predicate(point):
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, len(points)


def moving_seconds(points: list[dict]) -> float:
    return sum(b["t_s"] - a["t_s"] for a, b in zip(points, points[1:]) if a["motion"] == "moving")


def stable_span(points: list[dict], c: LibraryConfig) -> bool:
    if points[-1]["t_s"] - points[0]["t_s"] < c.idle_min_s:
        return False
    if max(p["elevation_m"] for p in points) - min(p["elevation_m"] for p in points) > c.idle_height_range_m:
        return False
    if any(max(p[k] for p in points) - min(p[k] for p in points) > c.idle_attitude_range_deg
           for k in ("pitch_deg", "roll_deg")):
        return False
    headings = np.degrees(np.unwrap(np.radians([p["heading_deg"] for p in points])))
    if float(np.ptp(headings)) > c.idle_heading_range_deg:
        return False
    return max(distance_m(points[0], p) for p in points) <= c.idle_radius_m


def split_trajectory(points: list[dict], c: LibraryConfig) -> tuple[list[dict], list[dict]]:
    """Return non-overlapping index slices; every valid pose row is accounted for."""
    clips, exclusions = [], []
    offset = 0
    while offset < len(points):
        end = offset + 1
        while end < len(points) and points[end]["segment"] == points[offset]["segment"]:
            end += 1
        group = points[offset:end]
        times = [p["t_s"] for p in group]
        cuts = []
        for a, b in runs(group, lambda p: p["motion"] == "stationary"):
            span = group[a:b]
            if not stable_span(span, c):
                continue
            leading = span[0]["t_s"] - group[0]["t_s"] <= 2.0
            trailing = b == len(group)
            cut_a = 0 if leading else bisect_left(times, span[0]["t_s"] + c.context_s)
            cut_b = len(group) if trailing else bisect_right(times, span[-1]["t_s"] - c.context_s)
            if cut_b > cut_a:
                cuts.append((cut_a, cut_b, "long_static_observation"))
        cursor = 0
        start_reason = "source_start" if offset == 0 else "source_discontinuity"
        for a, b, reason in cuts + [(len(group), len(group), "source_end_or_discontinuity")]:
            if cursor < a:
                candidate = group[cursor:a]
                duration = candidate[-1]["t_s"] - candidate[0]["t_s"]
                record = {"start_index": offset + cursor, "end_index": offset + a,
                          "start_reason": start_reason, "end_reason": reason}
                if duration < c.min_clip_s:
                    exclusions.append({**record, "reason": "short_fragment"})
                elif moving_seconds(candidate) < c.min_moving_s:
                    exclusions.append({**record, "reason": "insufficient_motion"})
                else:
                    clips.append(record)
            if a < b:
                exclusions.append({"start_index": offset + a, "end_index": offset + b, "reason": reason})
            cursor = b
            start_reason = reason
        offset = end
    # These invariants check the partition, not whether a student changed.
    slices = sorted(clips + exclusions, key=lambda r: r["start_index"])
    assert slices and slices[0]["start_index"] == 0 and slices[-1]["end_index"] == len(points)
    assert all(a["end_index"] == b["start_index"] for a, b in zip(slices, slices[1:]))
    return clips, exclusions


def describe_slice(points: list[dict], item: dict) -> dict:
    a, b = item["start_index"], item["end_index"]
    return {**item, "source_start_s": points[a]["t_s"], "source_end_s": points[b - 1]["t_s"],
            "source_start_seq": points[a]["seq"], "source_end_seq": points[b - 1]["seq"],
            "duration_s": points[b - 1]["t_s"] - points[a]["t_s"], "rows": b - a}


def prepare_clip(points: list[dict], config: ReplayConfig) -> list[dict]:
    result = []
    for point in points:
        p = dict(point)
        p["clip_elapsed_s"] = p["t_s"] - points[0]["t_s"]
        # Do not export derivative/rule history from the removed side of a cut.
        if p["clip_elapsed_s"] < config.derivative_window_s + config.dwell_s:
            for key in ("vertical_speed_fpm_est", "ground_speed_kts_est", "turn_rate_deg_s_est"):
                p[key] = None
            for key in ("motion", "vertical_motion", "turn", "bank"):
                p[key] = "unknown"
        result.append(p)
    return result


def plot_session(points: list[dict], clips: list[dict], destination: Path, session_id: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True)
    times = np.array([p["t_s"] / 60 for p in points])
    for segment in sorted({p["segment"] for p in points}):
        indices = [i for i, p in enumerate(points) if p["segment"] == segment]
        axes[0].plot(times[indices], [points[i]["elevation_m"] for i in indices], color="#405c72", linewidth=0.8)
        axes[1].plot(times[indices], [points[i]["roll_deg"] for i in indices], color="#a9553b", linewidth=0.7)
    for i, clip in enumerate(clips, 1):
        left, right = clip["source_start_s"] / 60, clip["source_end_s"] / 60
        for ax in axes:
            ax.axvspan(left, right, color="#55ae9f", alpha=0.16)
        axes[0].text((left + right) / 2, 0.97, str(i), transform=axes[0].get_xaxis_transform(),
                     ha="center", va="top", fontsize=8, color="#12584e")
    axes[0].set_ylabel("Geometric altitude (m)")
    axes[1].set_ylabel("Roll (deg)")
    axes[1].set_xlabel("Session elapsed time (min)")
    for ax in axes:
        ax.grid(alpha=0.15)
        ax.spines[["right", "top"]].set_visible(False)
    axes[1].set_xlim(times[0], times[-1])
    fig.suptitle(f"{session_id} | Shaded intervals: retained trajectory clips", fontsize=11)
    fig.tight_layout()
    fig.savefig(destination, dpi=110)
    plt.close(fig)


def process_session(source: Path, out: Path, config: LibraryConfig) -> dict:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    quality = {}
    channels = [{"name": name, "index": i} for i, name in enumerate(POSE_FIELDS)]
    rc = ReplayConfig()
    points, boundaries = build_trajectory(pose_records(source / "states.jsonl", manifest["state_channels"], quality), channels, rc)
    if len(points) < 2:
        raise ValueError("Fewer than two usable pose records")
    slices, excluded = split_trajectory(points, config)
    output = out / "sessions" / source.name
    output.mkdir(parents=True, exist_ok=True)
    result = {"session_id": source.name, "aircraft": manifest["aircraft"]["description"],
              "complete": manifest.get("complete", False), "subject_id": None,
              "quality": quality, "valid_pose_rows": len(points),
              "recorded_duration_s": points[-1]["t_s"] - points[0]["t_s"],
              "continuous_segments": len({p["segment"] for p in points}),
              "boundaries": boundaries, "clips": [],
              "excluded": [describe_slice(points, r) for r in excluded],
              "review_status": "candidate_segmentation",
              "review_note": "Student and task boundaries are not identifiable from pose alone."}
    for number, item in enumerate(slices, 1):
        clip_id = f"{source.name.removesuffix('.partial')}-clip-{number:03d}"
        record = describe_slice(points, item)
        selected = points[item["start_index"]:item["end_index"]]
        record.update({"clip_id": clip_id, "session_id": source.name, "subject_id": None,
                       "boundary_status": "observation_boundary_not_student_label",
                       "moving_duration_s": moving_seconds(selected),
                       "altitude_min_m": min(p["elevation_m"] for p in selected),
                       "altitude_max_m": max(p["elevation_m"] for p in selected),
                       "max_abs_roll_deg": max(abs(p["roll_deg"]) for p in selected),
                       "review_flags": [], "field_sources": SOURCES})
        if record["duration_s"] > config.long_clip_review_s:
            record["review_flags"].append("long_continuous_span_identity_unknown")
        if item["end_index"] == len(points) and not result["complete"]:
            record["review_flags"].append("recording_ends_without_session_end")
        folder = output / clip_id
        folder.mkdir(exist_ok=True)
        clean = prepare_clip(selected, rc)
        write_csv(folder / "trajectory.csv", clean)
        summaries, checks = replay(clean, rc)
        with (folder / "summaries.jsonl").open("w", encoding="utf-8") as f:
            for row in summaries:
                row["clip_id"] = clip_id
                row["clip_elapsed_s"] = row["t_s"] - clean[0]["t_s"]
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        record["summary_rows"] = len(summaries)
        record["verification"] = checks
        record["trajectory_file"] = (folder / "trajectory.csv").relative_to(out).as_posix()
        record["summary_file"] = (folder / "summaries.jsonl").relative_to(out).as_posix()
        (folder / "metadata.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        result["clips"].append(record)
    result["retained_duration_s"] = sum(r["duration_s"] for r in result["clips"])
    result["retained_rows"] = sum(r["rows"] for r in result["clips"])
    result["excluded_rows"] = sum(r["rows"] for r in result["excluded"])
    assert result["retained_rows"] + result["excluded_rows"] == len(points)
    result["overview_file"] = (output / "overview.png").relative_to(out).as_posix()
    plot_session(points, result["clips"], output / "overview.png", source.name)
    (output / "segmentation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def write_index(out: Path, library: dict):
    e = html.escape
    gallery_link = '<a href="trajectories.html">Individual trajectory plots</a> | ' if (out / "trajectories.html").is_file() else ""
    sections = []
    for s in library["sessions"]:
        rows = []
        for c in s["clips"]:
            rows.append(f"<tr><td>{e(c['clip_id'].split('-clip-')[-1])}</td>"
                        f"<td>{c['source_start_s']/60:.2f} - {c['source_end_s']/60:.2f}</td>"
                        f"<td>{c['duration_s']/60:.1f}</td><td>{c['altitude_min_m']:.0f} - {c['altitude_max_m']:.0f}</td>"
                        f"<td>{e(', '.join(c['review_flags']) or 'No automatic review flag')}"
                        f"<br>{e(c.get('review_note', ''))}</td>"
                        f"<td><a href='{e(c['trajectory_file'])}'>CSV</a> | <a href='{e(c['summary_file'])}'>Summaries</a> | "
                        f"<a href='{e(c['trajectory_file'].replace('trajectory.csv','metadata.json'))}'>Metadata</a></td></tr>")
        note = e(s.get("review_note", ""))
        sections.append(f"<section><h2>{e(s['session_id'])}</h2><p>{s['recorded_duration_s']/60:.1f} recorded min / "
                        f"{s['retained_duration_s']/60:.1f} retained min / {len(s['clips'])} clips</p><p class='note'>{note}</p>"
                        f"<img src='{e(s['overview_file'])}' alt='Altitude and roll with retained intervals shaded'>"
                        f"<div class='scroll'><table><thead><tr><th>Clip</th><th>Session time (min)</th><th>Duration (min)</th>"
                        f"<th>Geometric altitude (m)</th><th>Review flags</th><th>Files</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>")
    text = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DA42 Trajectory Library</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#fafbf9;color:#24343e;font:15px/1.6 Arial,sans-serif;letter-spacing:0}}main{{max-width:1280px;margin:auto;padding:28px}}h1{{font-size:28px}}h2{{font-size:20px;overflow-wrap:anywhere}}section{{padding:20px 0;border-top:1px solid #cdd8dd}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #dce3e6}}a{{color:#167d78}}.note{{color:#6f5131}}.scroll{{overflow-x:auto}}@media(max-width:650px){{main{{padding:14px}}h1{{font-size:23px}}}}</style>
<main><h1>DA42 Trajectory Library</h1><p>{len(library['sessions'])} sessions / {library['clip_count']} retained clips / {library['retained_duration_s']/3600:.2f} retained hours</p>
<p>Pose-only trajectories. Clip boundaries are observation boundaries, not confirmed student or task changes.</p>
<p>Static intervals are indexed separately, not erased from original recordings. No controls or cockpit instruments are recovered.</p>
<p>{gallery_link}<a href="catalog.csv">Clip catalog</a> | <a href="excluded_intervals.csv">Excluded intervals</a> | <a href="library.json">Provenance and rules</a></p>
{''.join(sections)}</main></html>"""
    (out / "index.html").write_text(text, encoding="utf-8")


def write_catalog(out: Path, results: list[dict]):
    records = [{**{k: c[k] for k in ("clip_id", "session_id", "subject_id", "source_start_s", "source_end_s",
                "source_start_seq", "source_end_seq", "duration_s", "rows", "moving_duration_s",
                "start_reason", "end_reason", "boundary_status", "trajectory_file", "summary_file")},
                "review_flags": ";".join(c["review_flags"]), "review_note": c.get("review_note", "")}
               for s in results for c in s["clips"]]
    if records:
        write_csv(out / "catalog.csv", records)


def apply_review(out: Path, notes_path: Path):
    library = json.loads((out / "library.json").read_text(encoding="utf-8"))
    notes = json.loads(notes_path.read_text(encoding="utf-8"))
    sessions = {s["session_id"]: s for s in library["sessions"]}
    clips = {c["clip_id"]: c for s in sessions.values() for c in s["clips"]}
    if not set(notes["sessions"]) <= set(sessions) or not set(notes["clips"]) <= set(clips):
        raise ValueError("Review notes refer to unknown sessions or clips")
    for key, note in notes["sessions"].items():
        sessions[key]["review_note"] = note
        sessions[key]["review_status"] = "overview_inspected_identity_unconfirmed"
    for key, note in notes["clips"].items():
        clip = clips[key]
        clip["review_note"] = note
        clip["review_flags"] = sorted(set(clip["review_flags"] + ["low_vertical_excursion_motion_only"]))
        (out / clip["trajectory_file"]).with_name("metadata.json").write_text(
            json.dumps(clip, indent=2, ensure_ascii=False), encoding="utf-8")
    library["review"] = {"method": notes["method"], "date": notes["date"], "notes_file": notes_path.name}
    for s in sessions.values():
        (out / "sessions" / s["session_id"] / "segmentation.json").write_text(
            json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "library.json").write_text(json.dumps(library, indent=2, ensure_ascii=False), encoding="utf-8")
    write_catalog(out, library["sessions"])
    write_index(out, library)
    print(f"Applied overview notes to {len(notes['sessions'])} sessions and {len(notes['clips'])} clips; trajectories unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-notes", type=Path, help="Apply inspection notes to an existing library without reprocessing data")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if out == source or out.is_relative_to(source):
        parser.error("Output must be outside source sessions")
    if args.review_notes:
        apply_review(out, args.review_notes)
        return 0
    if out.exists():
        parser.error("Use a new output directory to avoid mixing library versions")
    sessions = sorted(p for p in source.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    if not sessions:
        parser.error("No collector sessions found")
    out.mkdir(parents=True)
    config = LibraryConfig()
    results = []
    for i, session in enumerate(sessions, 1):
        print(f"[{i}/{len(sessions)}] {session.name}", flush=True)
        result = process_session(session, out, config)
        results.append(result)
        print(f"  clips={len(result['clips'])}, retained_min={result['retained_duration_s']/60:.1f}, "
              f"boundaries={len(result['boundaries'])}, tail_rows={result['quality']['truncated_tail_rows']}", flush=True)
    library = {"schema_version": 1, "source_root": str(source), "source_profile": "visual_pose_only",
               "segmentation_config": asdict(config), "replay_config": asdict(ReplayConfig()),
               "subject_ids_available": False, "instructor_labels_available": False,
               "clip_count": sum(len(s["clips"]) for s in results),
               "recorded_duration_s": sum(s["recorded_duration_s"] for s in results),
               "retained_duration_s": sum(s["retained_duration_s"] for s in results),
               "sessions": results}
    excluded = [{"session_id": s["session_id"], **{k: r[k] for k in
                 ("reason", "source_start_s", "source_end_s", "source_start_seq", "source_end_seq", "duration_s", "rows")}}
                for s in results for r in s["excluded"]]
    write_catalog(out, results)
    if excluded:
        write_csv(out / "excluded_intervals.csv", excluded)
    (out / "library.json").write_text(json.dumps(library, indent=2, ensure_ascii=False), encoding="utf-8")
    write_index(out, library)
    print(json.dumps({k: library[k] for k in ("clip_count", "recorded_duration_s", "retained_duration_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
