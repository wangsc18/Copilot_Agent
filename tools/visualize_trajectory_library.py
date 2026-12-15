"""Plot each retained trajectory as a local horizontal track and altitude profile."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_trajectory_library import write_index

EARTH_RADIUS_KM = 6371.0


def render(library_dir: Path):
    library = json.loads((library_dir / "library.json").read_text(encoding="utf-8"))
    clips = [clip for session in library["sessions"] for clip in session["clips"]]
    plot_dir = library_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    sections = []
    keys = ("clip_elapsed_s", "latitude_deg", "longitude_deg", "elevation_m")
    for number, clip in enumerate(clips, 1):
        with (library_dir / clip["trajectory_file"]).open(encoding="utf-8-sig", newline="") as f:
            values = np.array([[float(row[key]) for key in keys] for row in csv.DictReader(f)])
        assert len(values) == clip["rows"] and np.isfinite(values).all()
        minutes, latitude, longitude, altitude = values.T
        minutes = minutes / 60
        lat = np.radians(latitude)
        lon = np.unwrap(np.radians(longitude))
        east = EARTH_RADIUS_KM * (lon - lon[0]) * np.cos(lat[0])
        north = EARTH_RADIUS_KM * (lat - lat[0])
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
        axes[0].plot(east, north, color="#167d78", linewidth=0.9, alpha=0.9)
        axes[0].scatter(east[0], north[0], marker="o", color="#243946", s=24, zorder=3, label="Start")
        axes[0].scatter(east[-1], north[-1], marker="x", color="#b95038", s=35, zorder=4, label="End")
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[0].set_xlabel("East from clip start (km)")
        axes[0].set_ylabel("North from clip start (km)")
        axes[0].set_title("Horizontal track")
        axes[0].legend(loc="best", fontsize=8)
        axes[1].plot(minutes, altitude, color="#375f99", linewidth=0.9)
        axes[1].set_xlabel("Clip elapsed time (min)")
        axes[1].set_ylabel("Geometric altitude (m)")
        axes[1].set_title("Altitude profile")
        axes[1].set_xlim(minutes[0], minutes[-1])
        # Keep numerical jitter in near-constant height from looking like a climb.
        if np.ptp(altitude) < 10:
            center = (float(np.min(altitude)) + float(np.max(altitude))) / 2
            axes[1].set_ylim(center - 5, center + 5)
        for ax in axes:
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.ticklabel_format(useOffset=False, style="plain", axis="both")
        fig.suptitle(f"{number:02d} | {clip['clip_id']} | {clip['duration_s']/60:.1f} min", fontsize=11)
        filename = f"{number:02d}_{clip['clip_id']}.png"
        fig.savefig(plot_dir / filename, dpi=130)
        plt.close(fig)
        tags = []
        if "low_vertical_excursion_motion_only" in clip["review_flags"]:
            tags.append("Low height variation: ground/setup unconfirmed")
        if "long_continuous_span_identity_unknown" in clip["review_flags"]:
            tags.append("Long clip: participant continuity unconfirmed")
        if "recording_ends_without_session_end" in clip["review_flags"]:
            tags.append("Recording ended without session end")
        e = html.escape
        sections.append(f"<article id='clip-{number:02d}'><h2>{number:02d} / {e(clip['clip_id'])}</h2>"
                        f"<p>{clip['duration_s']/60:.1f} min | Source T+ {clip['source_start_s']/60:.2f} - "
                        f"{clip['source_end_s']/60:.2f} min</p>"
                        f"<a href='plots/{filename}'><img loading='lazy' src='plots/{filename}' "
                        f"alt='Clip {number}: horizontal track and geometric altitude profile'></a>"
                        f"<p class='note'>{e('; '.join(tags))}</p>"
                        f"<p><a href='{e(clip['trajectory_file'])}'>Trajectory CSV</a> | "
                        f"<a href='{e(clip['summary_file'])}'>Summaries</a></p></article>")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>26 Trajectory Candidates</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#fafbf9;color:#233540;font:14px/1.6 Arial,sans-serif;letter-spacing:0}}main{{max-width:1560px;padding:24px;margin:auto}}h1{{font-size:27px}}h2{{font-size:16px;margin-bottom:0;overflow-wrap:anywhere}}p{{margin:6px 0}}a{{color:#146f68}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}}article{{padding:16px 0;border-top:1px solid #cbd6dd}}img{{width:100%;height:auto;display:block}}.note{{min-height:23px;color:#88513a}}header{{padding-bottom:24px}}@media(max-width:850px){{.grid{{grid-template-columns:1fr}}main{{padding:16px}}h1{{font-size:23px}}}}</style>
<main><header><h1>{len(clips)} Trajectory Candidates</h1><p>{library['retained_duration_s']/3600:.2f} retained hours / DA42 visual-feed recordings</p>
<p>Horizontal tracks use a local east/north approximation centred on each clip start. Axes are scaled independently per clip.</p>
<p>Height is geometric, not indicated altitude. Candidate clips are not confirmed students or complete flights.</p>
<p><a href="index.html">Session overview and segmentation</a> | <a href="catalog.csv">Clip catalog</a></p></header>
<div class="grid">{''.join(sections)}</div></main></html>"""
    (library_dir / "trajectories.html").write_text(page, encoding="utf-8")
    write_index(library_dir, library)
    print(f"Rendered {len(clips)} plots; source row counts checked. Gallery: {library_dir / 'trajectories.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    render(parser.parse_args().library.resolve())
