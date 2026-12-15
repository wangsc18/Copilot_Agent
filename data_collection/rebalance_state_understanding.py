"""Mine real training windows while freezing the v2 validation/test benchmark."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.prepare_state_understanding import (
    PRIMARY, SYSTEM_PROMPT, complete_label, context_for, dumps, load_rows, make_qa, save,
)
from training.state_understanding.protocol import CONTRACT_VERSION
from tools.build_vr_trajectory_library import write_csv


TARGETS = {
    "peak_order": {"not_applicable": 74, "altitude_first": 70, "roll_first": 70, "together": 45},
    "temporal_pattern": {"stable": 72, "complex": 44, "increasing": 35, "decreasing": 35,
                         "increase_then_decrease": 25, "decrease_then_increase": 25, "unknown": 21},
    "net_change": {"small_net_change": 75, "increase": 80, "decrease": 80, "unknown": 20},
}
MAJORITY = {"peak_order": "not_applicable", "temporal_pattern": "stable", "net_change": "small_net_change"}


@dataclass(frozen=True)
class MiningConfig:
    history_s: float = 30.0
    minimum_coverage_s: float = 29.5
    maximum_gap_s: float = 1.0
    scan_step_s: float = 5.0
    selection_gap_s: float = 10.0
    maximum_questions_per_anchor: int = 3
    maximum_majority_fraction: float = .35
    maximum_unknown_fraction: float = .15
    seed: int = 42


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def class_of(meta):
    if meta["expected"]["status"] == "unknown":
        return "unknown"
    key = {"peak_order": "order", "temporal_pattern": "pattern", "net_change": "net_direction"}[meta["task"]]
    return meta["expected"]["facts"][key]


def class_counts(items):
    return {task: dict(Counter(class_of(m) for m in items if m["task"] == task)) for task in TARGETS}


def candidate_frames(path, config):
    next_time = -math.inf
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            frame = json.loads(line)
            window = frame["temporal_evidence"]["windows"][1]
            if (frame["t_s"] >= next_time and window["coverage_s"] >= config.minimum_coverage_s
                    and window["max_gap_s"] <= config.maximum_gap_s):
                yield frame
                next_time = frame["t_s"] + config.scan_step_s


def mine(library, heldout_dates, config):
    candidates, clips = [], {}
    rejected_clips, rejected_questions = Counter(), Counter()
    for clip in load_rows(library / "catalog.csv"):
        if clip["session_id"][:8] in heldout_dates:
            rejected_clips["heldout_date"] += 1
            continue
        if float(clip["duration_s"]) < config.minimum_coverage_s:
            rejected_clips["shorter_than_history"] += 1
            continue
        if "extreme_attitude_requires_review" in clip["review_flags"].split(";"):
            rejected_clips["extreme_attitude_pending_review"] += 1
            continue
        rows = load_rows(library / clip["trajectory_file"])
        times = [float(row["t_s"]) for row in rows]
        anchor_count = 0
        for anchor, frame in enumerate(candidate_frames(library / clip["summary_file"], config)):
            end = bisect_right(times, frame["t_s"])
            start = bisect_left(times, frame["t_s"] - config.history_s)
            history = rows[start:end]
            assert history and float(history[-1]["t_s"]) <= frame["t_s"]
            assert len(history) == frame["temporal_evidence"]["windows"][1]["n_samples"]
            context = context_for(frame, history[-1])
            tasks = [("peak_order", "altitude_ft")]
            tasks += [(task, field) for task in ("temporal_pattern", "net_change") for field in PRIMARY]
            for task, field in tasks:
                result = make_qa(task, field, history, context, anchor)
                if result is None:
                    rejected_questions[task + ":raw_visible_disagreement"] += 1
                    continue
                question, answer = result
                candidates.append({
                    "id": f"{clip['clip_id']}:{frame['seq']}:r2:{task}:{field}",
                    "session_id": clip["session_id"], "clip_id": clip["clip_id"], "split": "train",
                    "date_group": clip["session_id"][:8], "source_seq": frame["seq"],
                    "as_of_s": frame["t_s"], "input_start_s": float(history[0]["t_s"]),
                    "input_end_s": float(history[-1]["t_s"]), "trajectory_file": clip["trajectory_file"],
                    "task": task, "field": field, "question": question,
                    "expected": complete_label(task, answer), "label_source": "deterministic_raw_measurements",
                    "question_origin": "constructed_state_question_not_recorded_dialogue",
                    "mining_version": "real_windows_round2",
                })
            anchor_count += 1
        if anchor_count:
            clips[clip["clip_id"]] = clip
        else:
            rejected_clips["no_complete_continuous_window"] += 1
        print(f"Mined {clip['clip_id']}: {anchor_count} windows", flush=True)
    return candidates, clips, {"rejected_clips": dict(rejected_clips), "rejected_questions": dict(rejected_questions)}


def select_candidates(candidates, preserved, config):
    rng = random.Random(config.seed)
    pools = defaultdict(lambda: defaultdict(list))
    for candidate in candidates:
        pools[(candidate["task"], class_of(candidate))][(candidate["session_id"], candidate["field"])].append(candidate)
    for groups in pools.values():
        for key, items in groups.items():
            rng.shuffle(items)
            groups[key] = deque(items)
    selected, used = [], set()
    session_counts = Counter(m["session_id"] for m in preserved)
    field_counts, counts, anchor_counts = Counter(), Counter(), Counter()
    selected_times = defaultdict(list)
    for m in preserved:
        anchor_counts[(m["clip_id"], m["source_seq"])] += 1

    def allowed(m):
        if m["id"] in used or anchor_counts[(m["clip_id"], m["source_seq"])] >= config.maximum_questions_per_anchor:
            return False
        times = selected_times[(m["task"], m["clip_id"], m["field"])]
        i = bisect_left(times, m["as_of_s"])
        return all(abs(t - m["as_of_s"]) >= config.selection_gap_s for t in times[max(0, i - 1):i + 1])

    def take(key, session=None):
        groups = pools[key]
        order = sorted((g for g in groups if session is None or g[0] == session),
                       key=lambda g: (session_counts[g[0]], field_counts[(key[0], g[1])], g))
        for group in order:
            queue = groups[group]
            while queue:
                m = queue.popleft()
                if allowed(m):
                    selected.append(m)
                    used.add(m["id"])
                    counts[key] += 1
                    session_counts[m["session_id"]] += 1
                    field_counts[(m["task"], m["field"])] += 1
                    anchor_counts[(m["clip_id"], m["source_seq"])] += 1
                    insort(selected_times[(m["task"], m["clip_id"], m["field"])], m["as_of_s"])
                    return True
        return False

    available = Counter((m["task"], class_of(m)) for m in candidates)
    # Reserve real examples for newly included sessions before filling class budgets.
    for session in sorted({m["session_id"] for m in candidates} - set(session_counts)):
        keys = [k for k, groups in pools.items() if k[1] in TARGETS[k[0]] and any(g[0] == session for g in groups)]
        keys.sort(key=lambda k: (available[k] / TARGETS[k[0]][k[1]], k))
        for key in keys:
            if counts[key] < TARGETS[key[0]][key[1]] and take(key, session):
                break

    for task, targets in TARGETS.items():
        for label in sorted(targets, key=lambda k: (available[(task, k)] / targets[k], k)):
            while counts[(task, label)] < targets[label] and take((task, label)):
                pass
        budget = sum(targets.values())
        while sum(counts[(task, label)] for label in targets) < budget:
            eligible = [label for label in targets
                        if not (label == MAJORITY[task] and counts[(task, label)] >= math.floor(budget * config.maximum_majority_fraction))
                        and not (label == "unknown" and counts[(task, label)] >= math.floor(budget * config.maximum_unknown_fraction))]
            eligible.sort(key=lambda label: (counts[(task, label)] / targets[label], label))
            if not any(take((task, label)) for label in eligible):
                break
    return selected


def materialize(selected, clips, library):
    by_frame = defaultdict(list)
    for m in selected:
        by_frame[(m["clip_id"], m["source_seq"])].append(m)
    samples = {}
    for clip_id in sorted({m["clip_id"] for m in selected}):
        clip = clips[clip_id]
        rows = load_rows(library / clip["trajectory_file"])
        by_seq = {int(row["seq"]): row for row in rows}
        with (library / clip["summary_file"]).open(encoding="utf-8") as handle:
            for line in handle:
                frame = json.loads(line)
                for m in by_frame.get((clip_id, frame["seq"]), []):
                    context = context_for(frame, by_seq[frame["seq"]])
                    samples[m["id"]] = {
                        "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": dumps({"question": m["question"], **context})}],
                        "completion": [{"role": "assistant", "content": dumps(m["expected"])}],
                    }
    assert len(samples) == len(selected)
    return samples


def build(library, frozen, output, config):
    if output.exists():
        raise ValueError("Use a new output directory; frozen datasets are never overwritten")
    old_manifest = json.loads((frozen / "manifest.json").read_text("utf-8"))
    if old_manifest["contract_version"] != CONTRACT_VERSION:
        raise ValueError("Expected a matching frozen v2 benchmark")
    old_meta = read_jsonl(frozen / "provenance.jsonl")
    heldout = [m for m in old_meta if m["split"] != "train"]
    heldout_dates = {m["date_group"] for m in heldout}
    old_train_meta = [m for m in old_meta if m["split"] == "train"]
    old_train = read_jsonl(frozen / "train.jsonl")
    preserved = [m for m in old_train_meta if m["task"] not in TARGETS]
    candidates, clips, scanning = mine(library, heldout_dates, config)
    print("Available classes: " + dumps(class_counts(candidates)), flush=True)
    selected = select_candidates(candidates, preserved, config)
    samples = materialize(selected, clips, library)
    records = [(old_train[m["split_row"]], m) for m in preserved]
    records += [(samples[m["id"]], {k: v for k, v in m.items() if k != "question"}) for m in selected]
    random.Random(config.seed).shuffle(records)
    output.mkdir(parents=True)
    with (output / "train.jsonl").open("w", encoding="utf-8") as data, (output / "provenance.jsonl").open("w", encoding="utf-8") as provenance:
        for index, (sample, m) in enumerate(records):
            m = {**m, "split_row": index}
            records[index] = (sample, m)
            data.write(dumps(sample) + "\n")
            provenance.write(dumps(m) + "\n")
        for m in heldout:
            provenance.write(dumps(m) + "\n")
    for name in ("validation.jsonl", "test.jsonl", "excluded_questions.json"):
        shutil.copyfile(frozen / name, output / name)
    train_meta = [m for _, m in records]
    all_meta = train_meta + heldout
    counts = dict(Counter(m["split"] for m in all_meta))
    groups = {m["session_id"]: {"split": m["split"], "date_group": m["date_group"]} for m in all_meta}
    manifest = {
        "schema_version": 2, "contract_version": CONTRACT_VERSION, "dataset_version": "vr_round2",
        "source_library": str(library.resolve()), "frozen_benchmark": str(frozen.resolve()),
        "config": asdict(config), "counts": counts, "split_groups": groups,
        "source_sessions": len(groups), "source_clips": len({m["clip_id"] for m in all_meta}),
        "task_counts": {s: dict(Counter(m["task"] for m in all_meta if m["split"] == s)) for s in counts},
        "maximum_record_characters": max(len(dumps(sample)) for sample, _ in records),
        "token_lengths_verified": False, "validation_test_bytes_unchanged": True,
        "heldout_dates_not_mined": sorted(heldout_dates),
        "original_nonfocus_examples_preserved": len(preserved), "mined_examples_selected": len(selected),
        "synthetic_examples": 0, "repeated_sample_ids": 0,
        "training_scope": "State understanding, not pilot intent, policy supervision or certified flight quality",
        "split_scope": "Acquisition dates held out; participant identities unavailable",
    }
    save(output / "manifest.json", manifest)
    save(output / "sampling_report.json", {
        "before": class_counts(old_train_meta), "candidate_counts": class_counts(candidates),
        "target_counts": TARGETS, "after": class_counts(train_meta), **scanning,
        "candidate_sessions": len({m["session_id"] for m in candidates}),
        "selected_training_sessions": len({m["session_id"] for m in train_meta}),
        "uncovered_candidate_sessions": sorted({m["session_id"] for m in candidates} - {m["session_id"] for m in train_meta}),
        "task_budget_shortfalls": {task: sum(targets.values()) - sum(m["task"] == task for m in selected)
                                   for task, targets in TARGETS.items()},
    })
    examples = {}
    for sample, m in records:
        examples.setdefault(m["task"] + ":" + (class_of(m) if m["task"] in TARGETS else m["expected"]["status"]),
                            {"provenance": m, "sample": sample})
    save(output / "examples.json", examples)
    by_window = defaultdict(list)
    for m in train_meta:
        by_window[(m["clip_id"], m["source_seq"])].append(m)
    windows = []
    for entries in by_window.values():
        m = entries[0]
        windows.append({k: m[k] for k in ("session_id", "clip_id", "source_seq", "input_start_s", "input_end_s", "trajectory_file")} |
                       {"questions": len(entries), "tasks": ";".join(sorted({e["task"] for e in entries}))})
    write_csv(output / "selected_windows.csv", sorted(windows, key=lambda r: (r["session_id"], r["input_start_s"])))
    coverage = []
    selected_by_session = Counter(m["session_id"] for m in train_meta)
    candidates_by_session = Counter(m["session_id"] for m in candidates)
    for session in load_rows(library / "session_inventory.csv"):
        sid = session["session_id"]
        reason = ("heldout_date_not_used_for_training" if sid[:8] in heldout_dates else "included" if selected_by_session[sid]
                  else "quarantined_source" if session["status"] == "quarantined" else "no_retained_clip" if not int(session["clip_count"] or 0)
                  else "no_eligible_30s_window_or_pending_review")
        coverage.append({"session_id": sid, "source_status": session["status"], "reason": reason,
                         "candidate_questions": candidates_by_session[sid], "selected_questions": selected_by_session[sid],
                         "selected_windows": sum(w["session_id"] == sid for w in windows)})
    write_csv(output / "session_coverage.csv", coverage)
    print(dumps({"counts": counts, "training_sessions": len(selected_by_session), "classes": class_counts(train_meta)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.library, args.frozen, args.output, MiningConfig())


if __name__ == "__main__":
    main()
