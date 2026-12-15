"""Trial offline partner-observation data; never labels pilot intent or assistance."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
import copy
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_core.temporal_state_summary import summarize_signal
from data_collection.joint_observation import ControlHistory, LABELS, ObservationConfig, PHASES


VERSION = "partner-understanding-v1"
STATE_SPECS = {
    "altitude_ft": ("ft", 5.0, "indicated_altitude"),
    "airspeed_kts": ("kt", 1.0, "indicated_airspeed"),
    "pitch_deg": ("deg", .5, "attitude"),
    "roll_deg": ("deg", 1.0, "signed_attitude"),
    "vertical_speed_fpm": ("ft/min", 50.0, "vertical_speed_indicator"),
    "elevation_m": ("m", 1.5, "geometric_height_not_indicated_altitude"),
    "heading_true_deg": ("deg", 1.0, "true_heading"),
    "heading_magnetic_deg": ("deg", 1.0, "magnetic_heading"),
}
FORECAST_FIELDS = ("altitude_ft", "airspeed_kts", "pitch_deg", "roll_deg")
STATE_LABELS = {"altitude_ft": "指示高度", "airspeed_kts": "指示空速", "pitch_deg": "俯仰角", "roll_deg": "有符号坡度角"}
SYSTEM_PROMPT = (
    "你是模拟飞行中的协作副驾驶，本任务仅做伙伴操作观察和短期态势预测，不执行操纵。"
    "输入仅包含当前及过去的记录，所有输入时间偏移<=0。只输出status、answer、facts构成的JSON；"
    "answer为简短中文，不输出推理过程。操纵输入不等于姿态角或实际舵面，"
    "记录不能识别人还是自动驾驶在操纵，不猜测学员意图、操作好坏、因果或应否接管。"
    "净变化小不等于过程中没有操作。预测不假定伙伴将保持当前操纵，未来操纵没有提供。"
    "预测值是对后续状态的估计，不声称未来已经发生；不编造置信度。"
)
QUESTIONS = {
    "partner_action": "过去10秒哪些操纵通道相对窗口初值有超过通道容差的变化？分别报告净变化及方向、首次超阈值记录时刻；命令阶段通道单独报告活动。不要推断意图或操作者。",
    "partner_response": "联合概括过去10秒的操纵变化与飞机状态变化。报告变化过的操纵通道，以及可用状态的初值、当前值、净变化和方向；仅描述记录，不把变化归因于某一个操纵。",
}


@dataclass(frozen=True)
class BuildConfig:
    history_s: float = 10.0
    step_s: float = 10.0
    edge_tolerance_s: float = .5
    maximum_state_gap_s: float = 1.0
    maximum_control_gap_s: float = .5
    endpoint_tolerance_s: float = .25
    maximum_segments: int = 12
    forecast_horizons_s: tuple[float, ...] = (1.0, 3.0, 5.0)
    train_observation_per_task: int = 600
    train_forecast_per_horizon: int = 400
    seed: int = 42


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rounded(value):
    return round(float(value), 4) if value is not None and math.isfinite(value) else None


def direction(delta, tolerance):
    return "increase" if delta > tolerance else "decrease" if delta < -tolerance else "small_net_change"


class StateHistory:
    """Read the manifest, not CSV aliases that may conflate instrument and pose fields."""

    def __init__(self, rows, channels):
        self.rows = rows
        self.times = [r["elapsed_us"] / 1e6 for r in rows]
        if len(rows) < 2 or any(not math.isfinite(t) for t in self.times) or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("States require increasing acquisition timestamps")
        width = len(channels)
        if any(len(r["x"]) != width or len(r.get("valid", [True] * width)) != width for r in rows):
            raise ValueError("State vector/mask width differs from manifest")
        matrix = np.asarray([r["x"] for r in rows], dtype=float)
        mask = np.asarray([r.get("valid", [True] * width) for r in rows], dtype=bool)
        self.values, self.fields, self.auxiliary = {}, {}, {}
        self.clock = None
        self.flags = {}
        for channel in channels:
            name, source = channel["name"], channel.get("selected_source", "unavailable")
            values = matrix[:, channel["index"]].copy()
            values[~mask[:, channel["index"]] | ~np.isfinite(values)] = np.nan
            if name == "sim_running_time_s":
                self.clock = values
            if name in {"sim_paused", "sim_in_replay", "sim_speed_actual"}:
                self.flags[name] = values
            if name.startswith("heading"):
                name = ("heading_true_deg" if source.endswith("/position/psi") else
                        "heading_magnetic_deg" if "mag" in source.lower() else "heading_unspecified")
            if name in STATE_SPECS:
                if name == "airspeed_kts":
                    values[values < 0] = np.nan
                if name == "pitch_deg":
                    values[np.abs(values) > 90] = np.nan
                if name == "roll_deg":
                    values[np.abs(values) > 180] = np.nan
                if name == "altitude_ft" and source.endswith("/position/elevation"):
                    continue
                self.values[name] = values
                unit, tolerance, kind = STATE_SPECS[name]
                self.fields[name] = {"unit": unit, "tolerance": tolerance, "kind": kind, "source": source}
            elif name.startswith(("nav", "adf", "gps", "ils", "hsi")) or name in {"on_ground", "agl_m", "engine_rpm_1", "fuel_flow_kg_sec_1", "sim_speed_actual"}:
                if name in {"engine_rpm_1", "fuel_flow_kg_sec_1", "agl_m"}:
                    values[values < 0] = np.nan
                self.auxiliary[name] = values

    def continuity_issue(self, start, end, config):
        times = self.times[start:end]
        if len(times) < 2 or max(np.diff(times)) > config.maximum_state_gap_s:
            return "state_gap_or_insufficient_rows"
        for name in ("sim_paused", "sim_in_replay"):
            if name in self.flags and np.any(self.flags[name][start:end] > .5):
                return name
        if "sim_speed_actual" in self.flags and np.any(self.flags["sim_speed_actual"][start:end] <= 0):
            return "simulation_not_advancing"
        if self.clock is not None:
            values = self.clock[start:end]
            if np.isfinite(values).all() and np.any(np.diff(values) < -.01):
                return "simulation_clock_reset"
        return None


def make_observation(states, controls, index, config):
    cutoff = states.times[index]
    start = bisect_left(states.times, cutoff - config.history_s)
    if cutoff - states.times[start] < config.history_s - config.edge_tolerance_s:
        return None, "history_too_short"
    issue = states.continuity_issue(start, index + 1, config)
    if issue:
        return None, issue
    times = np.asarray(states.times[start:index + 1]) - cutoff
    signals = {}
    for name, values in states.values.items():
        data = values[start:index + 1].copy()
        if name.startswith("heading") and np.isfinite(data).all():
            data = np.degrees(np.unwrap(np.radians(data)))
        raw = summarize_signal(times, data, states.fields[name]["tolerance"])
        signal = {k: rounded(v) if isinstance(v, float) else v for k, v in raw.items()
                  if k in {"current", "start", "delta", "min", "max", "min_at_s", "max_at_s", "quality", "valid_samples"}}
        segments = raw.get("segments", [])
        signal["trajectory_complete"] = raw["quality"] == "valid" and len(segments) <= config.maximum_segments
        signal["segments"] = ([[rounded(s[k]) for k in ("start_s", "end_s", "start", "end")] for s in segments]
                              if signal["trajectory_complete"] else [])
        signals[name] = signal
    window = controls.window(cutoff)
    control_evidence = controls.summarize(window)
    control_evidence["end_timestamp_s"] = 0
    context = {
        "observation_version": VERSION, "input_condition": "state_control",
        "time_basis": "acquisition seconds relative to observation cutoff; all evidence <=0",
        "history_s": config.history_s,
        "state_evidence": {"fields": states.fields, "coverage_s": rounded(-times[0]),
                           "max_gap_s": rounded(max(np.diff(times))), "signals": signals},
        "control_evidence": control_evidence,
        "current_auxiliary_readings": {k: rounded(v[index]) for k, v in states.auxiliary.items()},
        "task_and_dialogue": {"status": "not_supplied", "reason": "no_segment_specific_verified_goal_or_aligned_dialogue"},
        "interpretation": {"actor": "unknown_human_or_automation", "intent": "not_labelled",
                           "causality": "not_identified_from_this_observational_record",
                           "configuration": "input_or_handle_is_not_actual_surface_feedback"},
    }
    return {"context": context, "start": start, "end": index, "controls_window": window,
            "cutoff": cutoff}, None


def action_reference(controls, observation):
    window = observation["controls_window"]
    changed, commands, unavailable = [], [], []
    for name, spec in controls.fields.items():
        values = window["values"][name]
        valid = window["coverage_complete"] and len(values) and np.isfinite(values).all()
        if not valid:
            unavailable.append(name)
            continue
        if spec["kind"] == "command_phase":
            active = np.flatnonzero(values != 0)
            commands.append({"control": name, "observed_activity": bool(len(active)),
                             "last_phase": PHASES[int(values[-1])],
                             "last_nonidle_at_s": rounded(window["times"][active[-1]]) if len(active) else None})
        else:
            departed = np.flatnonzero(np.abs(values - values[0]) > spec["tolerance"])
            if len(departed):
                delta = float(values[-1] - values[0])
                changed.append({"control": name, "delta": rounded(delta),
                                "net_direction": direction(delta, spec["tolerance"]),
                                "first_change_at_s": rounded(window["times"][departed[0]])})
    return {"window_s": controls.config.history_s, "changed_controls": changed,
            "command_activity": commands, "unavailable_controls": unavailable}


def response_reference(states, observation, action):
    start, end = observation["start"], observation["end"]
    changes, unavailable = [], []
    for name in FORECAST_FIELDS:
        values = states.values.get(name)
        if values is None or not np.isfinite(values[start:end + 1]).all():
            unavailable.append(name)
            continue
        a, b = float(values[start]), float(values[end])
        changes.append({"field": name, "unit": STATE_SPECS[name][0], "start": rounded(a),
                        "current": rounded(b), "delta": rounded(b - a),
                        "net_direction": direction(b - a, STATE_SPECS[name][1])})
    return {"window_s": observation["context"]["history_s"],
            "changed_controls": [a["control"] for a in action["changed_controls"]],
            "state_changes": changes, "unavailable_states": unavailable}


def make_candidates(states, controls, index, config):
    observation, issue = make_observation(states, controls, index, config)
    if issue:
        return [], [{"task": "all", "horizon_s": 0, "reason": issue}]
    context, cutoff = observation["context"], observation["cutoff"]
    window = observation["controls_window"]
    common = {"source_seq": states.rows[index]["seq"], "as_of_s": cutoff,
              "input_start_s": min(states.times[observation["start"]], window["source_start_s"] or cutoff),
              "input_end_s": max(states.times[index], window["source_end_s"] or cutoff),
              "state_source_start_seq": states.rows[observation["start"]]["seq"],
              "state_source_end_seq": states.rows[index]["seq"],
              "control_start_s": window["source_start_s"], "control_end_s": window["source_end_s"]}
    action = action_reference(controls, observation)
    response = response_reference(states, observation, action)
    names = [LABELS.get(x["control"], x["control"]) for x in action["changed_controls"]]
    action_text = "记录到超阈值变化的通道：" + "、".join(names) + "。" if names else "未记录到可用通道相对窗口初值的超阈值变化。"
    if action["unavailable_controls"]:
        action_text += "部分通道记录不完整，不能据此断言没有操作。"
    candidates = [{**common, "task": "partner_action", "horizon_s": 0,
                   "question": QUESTIONS["partner_action"], "context": context,
                   "label_class": "multi_control" if len(names) > 1 else "single_control" if names else "no_observed_change",
                   "expected": {"status": "known", "answer": action_text, "facts": action}}]
    if response["state_changes"]:
        changes_text = "；".join(f"{STATE_LABELS[x['field']]}净变化{x['delta']:+.3f} {x['unit']}" for x in response["state_changes"])
        active = any(x["net_direction"] != "small_net_change" for x in response["state_changes"])
        candidates.append({**common, "task": "partner_response", "horizon_s": 0,
                           "question": QUESTIONS["partner_response"], "context": context,
                           "label_class": f"controls_{'changed' if names else 'not_changed'}__states_{'changed' if active else 'small_net_change'}",
                           "expected": {"status": "known", "answer": action_text + changes_text + "。仅描述同期记录，不断言单一操纵导致这些变化。", "facts": response}})
    # Choose requested channels from PAST availability, never from the future outcome.
    targets = [x["field"] for x in response["state_changes"]]
    rejected = []
    for horizon in config.forecast_horizons_s:
        endpoint = bisect_right(states.times, cutoff + horizon) - 1
        reason = ("too_few_past_targets" if len(targets) < 2 else
                  "future_endpoint_missing" if endpoint <= index or cutoff + horizon - states.times[endpoint] > config.endpoint_tolerance_s else
                  states.continuity_issue(observation["start"], endpoint + 1, config))
        if not reason and any(not np.isfinite(states.values[name][index:endpoint + 1]).all() for name in targets):
            reason = "requested_future_signal_missing"
        if reason:
            rejected.append({"task": "partner_forecast", "horizon_s": horizon, "reason": reason})
            continue
        results = []
        for name in targets:
            current, value = states.values[name][index], states.values[name][endpoint]
            delta = value - current
            results.append({"field": name, "unit": STATE_SPECS[name][0], "value": rounded(value),
                            "delta": rounded(delta), "net_direction": direction(delta, STATE_SPECS[name][1])})
        text = "预测" + f"{horizon:g}秒后：" + "；".join(f"{STATE_LABELS[x['field']]}约{x['value']:.3f} {x['unit']}，净变化{x['delta']:+.3f}" for x in results) + "。"
        candidates.append({**common, "task": "partner_forecast", "horizon_s": horizon,
                           "question": f"仅依据当前及过去的记录，预测约{horizon:g}秒后各指定状态的末值、相对当前的净变化和方向。未来操纵未知，不假设输入保持不变。",
                           "requested_fields": targets, "context": context,
                           "label_start_s": cutoff, "label_end_s": states.times[endpoint],
                           "actual_horizon_s": states.times[endpoint] - cutoff,
                           "label_source_start_seq": states.rows[index]["seq"],
                           "label_source_end_seq": states.rows[endpoint]["seq"],
                           "label_class": ":".join(f"{x['field']}={x['net_direction']}" for x in results),
                           "expected": {"status": "known", "answer": text, "facts": {"horizon_s": horizon, "states": results}}})
    return candidates, rejected


def choose_training(candidates, config):
    selected = []
    rng = random.Random(config.seed)
    groups = defaultdict(list)
    for item in candidates:
        groups[(item["task"], item["horizon_s"])].append(item)
    for (task, _), group in sorted(groups.items()):
        budget = config.train_forecast_per_horizon if task == "partner_forecast" else config.train_observation_per_task
        pools = defaultdict(list)
        for item in group:
            pools[(item["session_id"], item["label_class"])].append(item)
        for key, values in list(pools.items()):
            rng.shuffle(values)
            pools[key] = deque(values)
        sessions, classes = Counter(), Counter()
        for _ in range(budget):
            if not pools:
                break
            key = min(pools, key=lambda k: (sessions[k[0]], classes[k[1]], k))
            selected.append(pools[key].popleft())
            sessions[key[0]] += 1
            classes[key[1]] += 1
            if not pools[key]:
                del pools[key]
    rng.shuffle(selected)
    return selected


def sft_row(item, state_only=False):
    context = copy.deepcopy(item["context"])
    if state_only:
        context["input_condition"] = "state_only"
        context.pop("control_evidence")
    content = {"question": item["question"], **context}
    if item["task"] == "partner_forecast":
        content["requested_fields"] = item["requested_fields"]
        content["forecast_horizon_s"] = item["horizon_s"]
    return {"prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": dumps(content)}],
            "completion": [{"role": "assistant", "content": dumps(item["expected"])}]}


def inventory(session, split):
    path = Path(session["source_directory"])
    def optional_json(name):
        try:
            return json.loads((path / name).read_text("utf-8-sig"))
        except (OSError, ValueError):
            return {}
    setup, audio = optional_json("session_setup_snapshot.json"), optional_json("audio_manifest.json")
    marks = Counter()
    if (path / "instructor_marks.jsonl").exists():
        for line in (path / "instructor_marks.jsonl").read_text("utf-8-sig").splitlines():
            try:
                marks[json.loads(line).get("kind", "unknown")] += 1
            except ValueError:
                marks["unreadable_line"] += 1
    transcript = path / "transcript.jsonl"
    annotations = path / ".copilot-annotations"
    return {"session_id": session["session_id"], "split": split,
            "task_text": setup.get("task_text", ""), "audio_file_exists": (path / "audio.wav").exists(),
            "audio_manifest_exists": bool(audio), "audio_capture_valid": audio.get("capture_valid"),
            "audio_signal_detected": audio.get("signal_detected"), "audio_speech_activity_detected": audio.get("speech_activity_detected"),
            "audio_timing_exists": (path / "audio_timing.jsonl").exists(),
            "audio_candidate_not_listened": bool(audio.get("capture_valid") and audio.get("signal_detected") and (path / "audio.wav").exists()),
            "transcript_exists": transcript.exists() and transcript.stat().st_size > 0,
            "annotation_files": len(list(annotations.rglob("annotations.json"))) if annotations.exists() else 0,
            "event_start_count": marks["event_start"], "event_end_count": marks["event_end"],
            "instructor_feedback_count": sum(marks[k] for k in ("instructor_comment", "instructor_score", "instructor_rating")),
            "event_kinds": dumps(dict(marks))}


def build(library_path, frozen, output, config):
    if output.exists():
        raise ValueError("Use a new output directory; previous datasets are not overwritten")
    library = json.loads((library_path / "library.json").read_text("utf-8"))
    frozen_manifest = json.loads((frozen / "manifest.json").read_text("utf-8"))
    source_meta = read_rows(frozen / "provenance.jsonl")
    selected_clips = {(p["session_id"], p["clip_id"]) for p in source_meta}
    split_groups = frozen_manifest["split_groups"]
    candidates, excluded, coverage, evidence = [], [], [], []
    used_clips = 0
    for session in library["sessions"]:
        sid = session["session_id"]
        if sid not in split_groups:
            continue
        split = split_groups[sid]["split"]
        evidence.append(inventory(session, split))
        manifest = json.loads((library_path / "sessions" / sid / "source_manifest.json").read_text("utf-8-sig"))
        for clip in session.get("clips", []):
            if (sid, clip["clip_id"]) not in selected_clips:
                continue
            used_clips += 1
            if "extreme_attitude_requires_review" in clip["review_flags"]:
                excluded.append({"session_id": sid, "clip_id": clip["clip_id"], "as_of_s": None, "task": "all", "horizon_s": 0, "reason": "extreme_attitude_pending_review"})
                continue
            states = StateHistory(read_rows(library_path / clip["state_file"]), manifest["state_channels"])
            controls = ControlHistory(read_rows(library_path / clip["control_file"]), manifest["control_channels"],
                                      ObservationConfig(history_s=config.history_s, edge_tolerance_s=config.edge_tolerance_s,
                                                        maximum_control_gap_s=config.maximum_control_gap_s))
            count_before, rejected_before = len(candidates), len(excluded)
            indexes = {bisect_right(states.times, deadline) - 1 for deadline in
                       np.arange(states.times[0] + config.history_s, states.times[-1] + .000001, config.step_s)}
            for index in sorted(indexes):
                rows, rejected = make_candidates(states, controls, index, config)
                for item in rows:
                    item.update(session_id=sid, clip_id=clip["clip_id"], split=split, date_group=split_groups[sid]["date_group"],
                                state_file=clip["state_file"], control_file=clip["control_file"],
                                offline_clip_category=clip["category"], review_flags=clip["review_flags"])
                    item["id"] = f"{clip['clip_id']}:{item['source_seq']}:{VERSION}:{item['task']}:{item['horizon_s']:g}"
                    assert item["input_end_s"] <= item["as_of_s"]
                    candidates.append(item)
                excluded.extend({"session_id": sid, "clip_id": clip["clip_id"], "as_of_s": states.times[index], **r} for r in rejected)
            coverage.append({"session_id": sid, "clip_id": clip["clip_id"], "split": split, "category": clip["category"],
                             "clip_duration_s": clip["duration_s"], "anchors": len(indexes), "candidates": len(candidates) - count_before,
                             "excluded": len(excluded) - rejected_before, "state_fields": ";".join(states.fields),
                             "control_channels": len(controls.fields), "core_control_pair_fraction": clip["core_control_pair_fraction"],
                             "sim_clock_recorded": states.clock is not None})
            print(f"Prepared {clip['clip_id']}: {len(candidates)-count_before} candidate examples", flush=True)
    selected = {s: ([p for p in candidates if p["split"] == s] if s != "train" else
                    choose_training([p for p in candidates if p["split"] == s], config)) for s in ("train", "validation", "test")}
    output.mkdir(parents=True)
    counts, representative, provenance, max_chars = {}, {}, [], 0
    for split, items in selected.items():
        counts[split] = dict(Counter(p["task"] for p in items))
        with (output / (split + ".jsonl")).open("w", encoding="utf-8") as stream:
            for index, item in enumerate(items):
                row = sft_row(item)
                stream.write(dumps(row) + "\n")
                meta = {k: v for k, v in item.items() if k not in {"context", "question"}}
                meta.update(split_row=index, label_source="recorded_measurements_not_intent_or_expert_judgement",
                            question_origin="constructed_question_not_recorded_dialogue")
                provenance.append(meta)
                max_chars = max(max_chars, sum(len(m["content"]) for m in row["prompt"]))
                if split == "train":
                    key = item["task"] + ":" + (str(item["horizon_s"]) if item["task"] == "partner_forecast" else item["label_class"])
                    representative.setdefault(key, {"provenance": meta, "sample": row})
        if split != "train":
            with (output / (split + "_forecast_state_only.jsonl")).open("w", encoding="utf-8") as stream:
                for item in items:
                    if item["task"] == "partner_forecast":
                        stream.write(dumps({"id": item["id"], **sft_row(item, state_only=True)}) + "\n")
    with (output / "provenance.jsonl").open("w", encoding="utf-8") as stream:
        stream.writelines(dumps(p) + "\n" for p in provenance)
    save(output / "examples.json", representative)
    write_csv(output / "clip_coverage.csv", coverage)
    write_csv(output / "session_evidence.csv", evidence)
    write_csv(output / "excluded_candidates.csv", excluded)
    manifest = {"dataset_version": VERSION, "stage": "offline_candidate_dataset_not_yet_wired_to_training_runner",
                "source_library": str(library_path.resolve()), "frozen_source_dataset": str(frozen.resolve()),
                "config": asdict(config), "counts": {s: len(p) for s, p in selected.items()}, "task_counts": counts,
                "candidate_counts": {s: dict(Counter(p["task"] for p in candidates if p["split"] == s)) for s in selected},
                "split_groups": split_groups, "source_clips": used_clips,
                "source_sessions": len(evidence), "maximum_prompt_characters": max_chars, "token_lengths_verified": False,
                "intent_examples": 0, "collaboration_examples": 0, "future_controls_in_input": False,
                "forecast_endpoint": "last real state sample at or before requested time; <=0.25s age",
                "forecast_status_known": "reference outcome is measurable, NOT a calibrated confidence claim",
                "heldout_selection": "fixed acquisition-time grid; no outcome balancing; test not evaluated",
                "training_selection": "balanced session/class pools with per-task/horizon budgets",
                "runtime_integration": "none", "generation_uses_llm_or_asr": False}
    save(output / "manifest.json", manifest)
    create_report(output, manifest, candidates, selected, coverage, evidence, excluded, representative)
    write_forecast_diagnostics(output)
    print(dumps({"counts": manifest["counts"], "task_counts": counts, "output": str(output)}), flush=True)


def create_report(output, manifest, candidates, selected, coverage, evidence, excluded, examples):
    train_evidence = [e for e in evidence if e["split"] == "train"]
    train_sessions = {p["session_id"] for p in selected["train"]}
    tasks = Counter(e["task_text"] for e in train_evidence)
    audio = sum(e["audio_file_exists"] for e in train_evidence)
    audio_candidates = sum(e["audio_candidate_not_listened"] for e in train_evidence)
    transcript = sum(e["transcript_exists"] for e in train_evidence)
    lines = ["# 伙伴操作理解与短期态势预测：试构建报告", "",
             "本次仅构建离线候选数据，不改在线 agent，不启动微调、API、ASR 或全量回归。旧数据及结果保持不变。", "",
             "## 1. 样本规模", "", "| 划分 | 操作观察 | 已发生响应 | 未来状态预测 | 总计 |", "| --- | ---: | ---: | ---: | ---: |"]
    for split, counts in manifest["task_counts"].items():
        lines.append(f"| {split} | {counts.get('partner_action', 0)} | {counts.get('partner_response', 0)} | {counts.get('partner_forecast', 0)} | {manifest['counts'][split]} |")
    lines += ["", f"来源为旧联合数据涉及的 {manifest['source_sessions']} 个 session、{manifest['source_clips']} 段轨迹。训练样本覆盖 {len(train_sessions)}/{len(train_evidence)} 个训练 session。",
              "训练按 session 和标签类型平衡抽样；验证、测试保留固定时间网格的自然比例，不按预测是否容易来筛选。划分沿用原 session/日期，测试集只生成标签，未调用模型评估。", "",
              "## 2. 训练数据覆盖", "", "| 任务 | 类别/时长 | 候选 | 选中 |", "| --- | --- | ---: | ---: |"]
    for task in ("partner_action", "partner_response", "partner_forecast"):
        rows = [p for p in candidates if p["split"] == "train" and p["task"] == task]
        buckets = Counter(str(p["horizon_s"]) if task == "partner_forecast" else p["label_class"] for p in rows)
        selected_buckets = Counter(str(p["horizon_s"]) if task == "partner_forecast" else p["label_class"] for p in selected["train"] if p["task"] == task)
        for label, count in sorted(buckets.items()):
            lines.append(f"| {task} | {label} | {count} | {selected_buckets[label]} |")
    lines += ["", "### 预测通道与响应分布", "", "| 划分 | 通道 | 可用标签数 | increase | decrease | small_net_change |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split, items in selected.items():
        by_field = defaultdict(Counter)
        for p in items:
            if p["task"] == "partner_forecast":
                for state in p["expected"]["facts"]["states"]:
                    by_field[state["field"]][state["net_direction"]] += 1
        for field, bucket in by_field.items():
            lines.append(f"| {split} | {field} | {sum(bucket.values())} | {bucket['increase']} | {bucket['decrease']} | {bucket['small_net_change']} |")
    lines += ["", "## 3. 当前能做与不能做", "",
              "- 操作观察：从原始控制向量、掩码、时间戳计算多通道变化及命令阶段活动，不把净变化小等同于没有操作。",
              "- 响应描述：计算同一历史窗口内状态的初末值、净变化与方向，不提供单一操纵的因果标签。",
              "- 未来预测：只输入过去10秒 state/control。每条预测1、3或5秒后的一个终点，不输入未来 controls、未来 state、片段阶段标签或事后任务信息。",
              "- 指示高度与几何高度、真航向与磁航向分别命名；不将地速补成空速。预测目标按过去可用性选择，若未来目标缺失则丢弃该条预测，不让模型预测缺失标签。",
              "- 预测答案为单次观测结果，不是因果效应、最优操作或已校准概率。变动的人类后续操作仍会影响可预测性。",
              "- 只复用现有保留轨迹的连续性筛选；新窗口另查采样间隔、显式暂停/回放和仿真时钟回退。字段缺失时不能独立保证仿真时钟/倍速正确。",
              "- 不生成学员真实意图、操作优劣、最佳提醒时机、是否应接管等没有可靠依据的标签。", "",
              "## 4. 意图和协作监督的证据缺口", "",
              f"训练来源 {len(train_evidence)} 个 session 中，{audio} 个有 audio.wav；其中 {audio_candidates} 个同时满足元数据 capture_valid 与 signal_detected，仅作为优先试听候选，尚未确认内容、说话者或与片段的覆盖关系。",
              f"发现 {transcript} 个非空 transcript.jsonl；任务文本共有 {len(tasks)} 种。",
              f"教员事件开始/结束：{sum(e['event_start_count'] + e['event_end_count'] for e in train_evidence)} 条；原始事件内教员评价：{sum(e['instructor_feedback_count'] for e in train_evidence)} 条；已有标注文件：{sum(e['annotation_files'] for e in train_evidence)} 个。",
              "这些计数只说明文件和元数据存在，不把没有录音、没有发言或没有批评当成负标签。"]
    for text, count in tasks.items():
        lines.append(f"- {count} 个 session 使用任务文本：`{text}`。该 session 级描述不能说明每个操作段的即时目标。")
    lines += ["", "补充方向（按优先级）：",
              "1. 先试听/转写一两个元数据正常且覆盖保留轨迹的音频，利用 audio_timing 对齐。多人训练环境必须确认说话者与本机的关系；不能把背景学员发言配成本机意图。",
              "2. 优先保留自然训练中明确表达的目标、修正、请求与分工，不要求教官为每个操纵机械标注意图。事后解释可作标签依据，但不能放入当时的输入。",
              "3. 从已有 agent 在线日志中挑选经执行反馈确认的协作案例，另建来源；旧回复和成功调用本身不等于最佳协作答案，不能直接全量蒸馏。",
              "4. 必要时构造少量带明确目标/角色的协作情景，标为构造样本并人工核对，不冒充航校真实对话或真实学员意图。",
              "5. 增加包含有效导航、AP 模式/目标/接管反馈、不同训练任务的来源。现有 raw input 不能区分人和自动驾驶，也不确认实际舵面到位。", "",
              "## 5. 评估和使用方式", "",
              "- 本目录只含新增任务，暂未和旧 QA 合并。prompt/completion 为 SFT 常用结构；新任务协议及评分器尚未接入 training/state_understanding/run.py，不能直接替换旧服务器数据。",
              "- validation_forecast_state_only.jsonl 与 test_forecast_state_only.jsonl 提供逐ID配对的 state-only 输入，答案与对应 state+control 预测一致；仅用于后续消融对比，不加入训练。",
              "- 预测评估需按通道/时长报告末值与净变化误差及方向，比较 state-only、state+control 和简单趋势外推；不把多个重叠窗口当作独立飞行或独立学员。",
              "- 同时报告响应变化类型、缺失率与延迟。没有训练/运行预测模型，不能由构建成功推断预测准确率或协作提升。",
              f"- 最大输入长度为 {manifest['maximum_prompt_characters']:,} 个字符，不是 tokens；真实 tokenizer 长度尚未验证。", "",
              "## 6. 排除情况", ""]
    for reason, n in Counter(e["reason"] for e in excluded).most_common():
        lines.append(f"- {reason}: {n}")
    lines += ["", "## 7. 文件", "", "- examples.md / examples.json：训练来源的可读样例和完整 prompt/completion。",
              "- train/validation/test.jsonl：仅新增任务。", "- provenance.jsonl：每题的来源、输入截止时间、标签区间、实际预测间隔。",
              "- clip_coverage.csv / session_evidence.csv / excluded_candidates.csv：覆盖、音频与任务证据、排除原因。",
              "- manifest.json：配置、来源划分和数量。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_preview(output, examples)


def write_preview(output, examples):
    preview = ["# 真实训练来源样例", "", "仅展示 train 样本；预测题的 future 标签不在模型输入中。完整输入见 examples.json。", ""]
    for key, example in examples.items():
        p, row = example["provenance"], example["sample"]
        content = json.loads(row["prompt"][-1]["content"])
        preview += [f"## {key}", "", f"来源：{p['session_id']} / {p['clip_id']}，state seq={p['source_seq']}。",
                    f"输入区间：{p['input_start_s']:.3f} 至 {p['input_end_s']:.3f} 秒；截止时刻 {p['as_of_s']:.3f} 秒。"]
        if p["task"] == "partner_forecast":
            preview.append(f"标签终点：{p['label_end_s']:.3f} 秒；实际间隔 {p['actual_horizon_s']:.3f} 秒。未来操作不提供。")
        preview += ["", "问题：" + content["question"], "", "可见当前状态：", "```json",
                    json.dumps({k: v.get("current") for k, v in content["state_evidence"]["signals"].items()}, ensure_ascii=False, indent=2),
                    "```", "", "参考回答：", "```json", json.dumps(p["expected"], ensure_ascii=False, indent=2), "```", ""]
    (output / "examples.md").write_text("\n".join(preview), encoding="utf-8")


def write_forecast_diagnostics(output):
    """Quantify easy-case prevalence and two no-model baselines on saved examples."""
    meta = read_rows(output / "provenance.jsonl")
    rows = {s: read_rows(output / (s + ".jsonl")) for s in ("train", "validation", "test")}
    buckets = defaultdict(list)
    active_examples = {}
    examples = json.loads((output / "examples.json").read_text("utf-8"))
    for p in meta:
        if p["task"] != "partner_forecast" or p["split"] == "test":
            continue
        row = rows[p["split"]][p["split_row"]]
        visible = json.loads(row["prompt"][-1]["content"])
        evidence = visible["state_evidence"]
        for target in p["expected"]["facts"]["states"]:
            signal = evidence["signals"][target["field"]]
            trend_delta = signal["delta"] / evidence["coverage_s"] * p["horizon_s"]
            tolerance = STATE_SPECS[target["field"]][1]
            buckets[(p["split"], p["horizon_s"], target["field"])].append({
                "last_value_absolute_error": abs(target["delta"]),
                "linear_trend_absolute_error": abs(trend_delta - target["delta"]),
                "last_value_direction_correct": target["net_direction"] == "small_net_change",
                "linear_trend_direction_correct": direction(trend_delta, tolerance) == target["net_direction"]})
        targets = p["expected"]["facts"]["states"]
        if p["split"] == "train" and any(x["net_direction"] != "small_net_change" for x in targets):
            score = (len(targets), sum(min(abs(x["delta"]) / STATE_SPECS[x["field"]][1], 10) for x in targets))
            key = f"partner_forecast:{p['horizon_s']}:changing"
            if key not in active_examples or score > active_examples[key][0]:
                active_examples[key] = (score, {"provenance": p, "sample": row})
    for key, (_, example) in active_examples.items():
        examples[key] = example
    save(output / "examples.json", examples)
    write_preview(output, examples)
    baseline = []
    for (split, horizon, field), values in sorted(buckets.items()):
        baseline.append({"split": split, "horizon_s": horizon, "field": field, "unit": STATE_SPECS[field][0], "n": len(values),
                         **{key: sum(v[key] for v in values) / len(values) for key in values[0]}})
    save(output / "naive_forecast_baselines.json", {
        "methods": {"last_value": "predict no change from current state",
                    "linear_trend": "extrapolate past-window net slope; no future controls or labels used as inputs"},
        "metrics": baseline, "note": "No model was trained or called. Baselines cover train/validation only; test remains reserved."})
    forecast_train = [p for p in meta if p["split"] == "train" and p["task"] == "partner_forecast"]
    target_counts, steady_counts = Counter(), Counter()
    for p in forecast_train:
        for state in p["expected"]["facts"]["states"]:
            target_counts[state["field"]] += 1
            steady_counts[state["field"]] += state["net_direction"] == "small_net_change"
    total = len(forecast_train)
    steady = "、".join(f"{STATE_LABELS[field]} {steady_counts[field] / target_counts[field]:.1%}" for field in ("altitude_ft", "pitch_deg", "roll_deg") if target_counts[field])
    extra = ["", "## 8. 试构建暴露的主要问题", "",
             f"- 空速预测标签只有 {target_counts['airspeed_kts']}/{total}（{target_counts['airspeed_kts'] / total:.1%}）条训练预测样本可用；这是按本版完整历史/结果要求统计的样本覆盖率，不是原始文件缺失率。缺失或负空速不能用地速替换。",
             f"- 训练预测中 small_net_change 的占比为：{steady}。短时长和地面片段较多，模型可能只靠保持当前值获得不错分数。",
             "- 因此下一版应增加有效仪表覆盖和空中动态片段，并单独报告动态子集；不能仅追求总体方向分类准确率。当前试构建不为凑类别而伪造轨迹。",
             "- 意图/协作题为零是缺少可靠监督，而非所有学员都没有意图或都不需要协助。优先补对齐且确认说话者的自然对话，以及真实目标/分工信息。", "",
             "### 验证集上的简单预测基线", "",
             "下表为无需模型的基线，不是微调效果。误差单位跟随通道；方向准确率较高也可能只是小变化较多。线性外推仅使用过去10秒的净斜率。",
             "", "| 时长(s) | 通道 | N | 保持当前值 MAE | 历史斜率外推 MAE | 保持当前值方向准确率 | 外推方向准确率 |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in baseline:
        if item["split"] == "validation":
            extra.append(f"| {item['horizon_s']:g} | {item['field']} ({item['unit']}) | {item['n']} | {item['last_value_absolute_error']:.3f} | {item['linear_trend_absolute_error']:.3f} | {item['last_value_direction_correct']:.1%} | {item['linear_trend_direction_correct']:.1%} |")
    report = output / "report.md"
    content = report.read_text("utf-8").split("\n## 8.")[0]
    report.write_text(content + "\n".join(extra) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "outputs/trajectory_library/vr_v2")
    parser.add_argument("--frozen", type=Path, default=ROOT / "outputs/state_understanding/vr_joint_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.library, args.frozen, args.output, BuildConfig())


if __name__ == "__main__":
    main()
