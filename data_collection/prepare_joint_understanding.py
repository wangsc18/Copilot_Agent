"""Build one mixed offline SFT dataset; retain original state-only examples."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.joint_observation import (
    ControlHistory, LABELS, OBSERVATION_VERSION, ObservationConfig, build_observation, state_series,
)
from data_collection.prepare_state_understanding import dumps, load_rows, save
from training.state_understanding.joint_protocol import EXTENSION_VERSION
from tools.build_vr_trajectory_library import write_csv


SYSTEM_PROMPT = (
    "你是模拟飞行副驾驶。依据给出的过去状态、操纵记录和质量信息回答，不执行操纵。"
    "只输出status、answer、facts构成的JSON，answer为简短中文。"
    "只描述记录到的事实，不猜测飞行员意图、行动来源或操作好坏。"
    "先后关系不是因果证据，控制输入和手柄值不是实际姿态或舵面位置。"
)
TASKS = ("control_change", "control_timing", "control_command", "control_state")
CONTROL_PAIRS = (("pitch_input", "roll_input"), ("pitch_input", "throttle_1"),
                 ("roll_input", "rudder_input"), ("flap_handle", "throttle_1"),
                 ("pitch_trim", "pitch_input"), ("left_toe_brake", "right_toe_brake"))
STATE_PAIRS = (("pitch_input", "pitch_deg"), ("roll_input", "roll_deg"),
               ("rudder_input", "heading_magnetic_deg"), ("throttle_1", "airspeed_kts"),
               ("throttle_1", "vertical_speed_fpm"), ("flap_handle", "airspeed_kts"),
               ("pitch_trim", "pitch_deg"))
STATE_LABELS = {"pitch_deg": "俯仰角", "roll_deg": "有符号坡度角", "heading_magnetic_deg": "磁航向",
                "airspeed_kts": "指示空速", "vertical_speed_fpm": "垂直速度"}


@dataclass(frozen=True)
class DatasetConfig:
    train_change: int = 600
    train_timing: int = 400
    train_command: int = 200
    train_joint: int = 600
    validation_per_task: int = 60
    test_per_task: int = 30
    maximum_unknown_fraction: float = .15
    maximum_inactive_fraction: float = .30
    minimum_same_task_spacing_s: float = 10
    maximum_new_questions_per_anchor: int = 3
    seed: int = 42


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def direction(delta, tolerance):
    return "unknown" if delta is None else "increase" if delta > tolerance else "decrease" if delta < -tolerance else "small_net_change"


def first_departure(times, values, tolerance):
    # Labels come from normalized raw records, not from the observation summary.
    for time, value in zip(times, values):
        if abs(float(value) - float(values[0])) > tolerance:
            return round(float(time), 4)
    return None


def control_reference(history, window, name):
    values = window["values"].get(name, np.array([]))
    fresh = bool(len(window["times"]) and window["times"][-1] >= -history.config.edge_tolerance_s)
    current = round(float(values[-1]), 4) if len(values) and np.isfinite(values[-1]) and fresh else None
    valid = bool(window["coverage_complete"] and len(values) and np.isfinite(values).all())
    if not valid:
        return {"valid": False, "current": current, "start": None, "delta": None, "change_at_s": None}
    return {"valid": True, "current": current, "start": round(float(values[0]), 4),
            "delta": round(float(values[-1] - values[0]), 4),
            "change_at_s": first_departure(window["times"], values, history.fields[name]["tolerance"])}


def order(a, b, first_name, second_name, tolerance):
    return "not_applicable" if a is None or b is None else "together" if abs(a - b) <= tolerance else first_name if a < b else second_name


def answer(status, text, facts):
    return {"status": status, "answer": text, "facts": facts}


def questions(history, window, state_rows, context):
    refs = {name: control_reference(history, window, name) for name in history.fields}
    for name, field in history.fields.items():
        label = LABELS.get(name, name)
        ref = refs[name]
        if field["kind"] == "command_phase":
            from data_collection.joint_observation import PHASES
            active = [(t, v) for t, v in zip(window["times"], window["values"][name]) if np.isfinite(v) and v != 0]
            activity = bool(active) if ref["valid"] else None
            facts = {"control": name, "observed_activity": activity, "last_phase": PHASES.get(ref["current"]),
                     "last_nonidle_at_s": round(float(active[-1][0]), 4) if active and ref["valid"] else None}
            text = "命令记录不完整，无法确认整个窗口的活动。" if activity is None else (
                f"记录到非idle阶段，最近在{abs(facts['last_nonidle_at_s']):.2f}秒前；最新阶段为{facts['last_phase']}，不代表执行成功。" if activity else "窗口内只有idle记录，未观察到命令活动。")
            yield "control_command", name, f"过去30秒{label}是否有非idle活动？最近发生于何时，最新记录阶段是什么？", answer("known" if ref["valid"] else "unknown", text, facts)
        else:
            change = direction(ref["delta"], field["tolerance"])
            facts = {"control": name, "start": ref["start"], "current": ref["current"],
                     "delta": ref["delta"], "net_direction": change, "unit": "ratio"}
            text = (f"{label}从{ref['start']:.4f}变为{ref['current']:.4f}，净变化{ref['delta']:+.4f}，分类为{change}。"
                    if ref["valid"] else "操纵记录不完整，不能确定整个窗口的净变化。")
            yield "control_change", name, f"过去30秒{label}的初值、当前值和净变化是什么？按该通道容差判断净变化方向。", answer("known" if ref["valid"] else "unknown", text, facts)
    for first, second in CONTROL_PAIRS:
        if first not in refs or second not in refs:
            continue
        a, b = refs[first], refs[second]
        valid = a["valid"] and b["valid"]
        relation = order(a["change_at_s"], b["change_at_s"], "first_control_first", "second_control_first", history.config.order_tolerance_s) if valid else "unknown"
        facts = {"first_control": first, "second_control": second,
                 "first_change_at_s": a["change_at_s"] if valid else None,
                 "second_change_at_s": b["change_at_s"] if valid else None, "order": relation}
        text = {"unknown": "操纵记录不完整，无法比较。", "not_applicable": "至少一个通道没有相对初值的超阈值变化，不适用。",
                "together": "两个通道首次超阈值变化的记录时间相差不超过1秒。",
                "first_control_first": f"{LABELS[first]}首次超阈值变化记录更早。",
                "second_control_first": f"{LABELS[second]}首次超阈值变化记录更早。"}[relation]
        yield "control_timing", first + ":" + second, f"过去30秒，{LABELS[first]}与{LABELS[second]}，哪个先相对窗口初值变化超过本通道容差？相差不超过1秒视为同时。", answer("known" if valid else "unknown", text, facts)
    fields = context["temporal_evidence"]["fields"]
    times = np.round([float(r["t_s"]) - window["end_s"] for r in state_rows], 4)
    continuous = bool(len(times) >= 2 and times[0] <= -history.config.history_s + history.config.edge_tolerance_s
                      and times[-1] >= -history.config.edge_tolerance_s and np.all(np.diff(times) > 0)
                      and max(np.diff(times)) <= 1)
    for control, state in STATE_PAIRS:
        if control not in refs:
            continue
        ref, values = refs[control], state_series(state_rows, state)
        valid = bool(ref["valid"] and continuous and np.isfinite(values).all())
        delta = round(float(values[-1] - values[0]), 3) if valid else None
        marker = first_departure(times, values, fields[state]["tolerance"]) if valid else None
        relation = order(ref["change_at_s"], marker, "control_first", "state_first", history.config.order_tolerance_s) if valid else "unknown"
        facts = {"control": control, "state_field": state, "control_delta": ref["delta"] if valid else None,
                 "state_delta": delta, "state_unit": fields[state]["unit"],
                 "control_net_direction": direction(ref["delta"] if valid else None, history.fields[control]["tolerance"]),
                 "state_net_direction": direction(delta, fields[state]["tolerance"]),
                 "control_change_at_s": ref["change_at_s"] if valid else None,
                 "state_change_at_s": marker, "order": relation}
        text = (f"操纵净变化{facts['control_delta']:+.4f}，{STATE_LABELS[state]}净变化{delta:+.3f} {facts['state_unit']}；记录顺序为{relation}，不据此断言因果。"
                if valid else "操纵或状态记录不完整，无法联合比较。")
        yield "control_state", control + ":" + state, f"过去30秒，{LABELS[control]}与{STATE_LABELS[state]}各自净变化多少、方向如何？哪个先相对窗口初值变化超过对应容差？只描述记录，不判断因果。", answer("known" if valid else "unknown", text, facts)


def bucket(item):
    truth, task = item["expected"], item["task"]
    if truth["status"] == "unknown":
        return "unknown"
    facts = truth["facts"]
    return str(facts[{"control_change": "net_direction", "control_timing": "order",
                      "control_state": "order", "control_command": "observed_activity"}[task]])


def choose(candidates, budget, config):
    rng = random.Random(config.seed)
    pools = defaultdict(list)
    for item in candidates:
        pools[(item["task"], bucket(item), item["session_id"], item["field"])].append(item)
    for key, values in pools.items():
        rng.shuffle(values)
        pools[key] = deque(values)
    selected, counts, session_counts, anchors = [], Counter(), Counter(), Counter()
    times = defaultdict(list)
    inactive = {"not_applicable", "small_net_change", "False"}
    while pools:
        ordered = sorted(pools, key=lambda key: (session_counts[key[2]], counts[(key[0], key[1])], key))
        taken = False
        for key in ordered:
            task, label, sid, field = key
            if counts[task] >= budget[task] or (label == "unknown" and counts[(task, label)] >= int(budget[task] * config.maximum_unknown_fraction)) or (label in inactive and counts[(task, label)] >= int(budget[task] * config.maximum_inactive_fraction)):
                del pools[key]
                continue
            queue = pools[key]
            while queue:
                item = queue.popleft()
                anchor = (item["clip_id"], item["source_seq"])
                key_time = (task, item["clip_id"], field)
                position = bisect_left(times[key_time], item["as_of_s"])
                near = times[key_time][max(0, position - 1):position + 1]
                if anchors[anchor] >= config.maximum_new_questions_per_anchor or any(abs(t - item["as_of_s"]) < config.minimum_same_task_spacing_s for t in near):
                    continue
                selected.append(item)
                counts[task] += 1
                counts[(task, label)] += 1
                session_counts[sid] += 1
                anchors[anchor] += 1
                insort(times[key_time], item["as_of_s"])
                taken = True
                break
            if not queue:
                del pools[key]
            if taken:
                break
        if not taken:
            break
    return selected


def build(library, frozen, output, config):
    if output.exists():
        raise ValueError("Choose a new output directory; existing datasets stay unchanged")
    old_manifest = json.loads((frozen / "manifest.json").read_text("utf-8"))
    if old_manifest["contract_version"] != "state-qa-v2":
        raise ValueError("Expected the frozen state-qa-v2 dataset")
    meta = read_jsonl(frozen / "provenance.jsonl")
    original = {s: read_jsonl(frozen / (s + ".jsonl")) for s in ("train", "validation", "test")}
    by_clip = defaultdict(dict)
    for item in meta:
        by_clip[item["clip_id"]].setdefault(item["source_seq"], item)
    catalog = {c["clip_id"]: c for c in load_rows(library / "catalog.csv")}
    candidates, observations, skipped, profiles = [], {}, [], {}
    observation_config = ObservationConfig()
    for clip_id, anchors in by_clip.items():
        clip = catalog[clip_id]
        if "extreme_attitude_requires_review" in clip["review_flags"].split(";"):
            skipped.append({"clip_id": clip_id, "reason": "extreme_attitude_pending_review"})
            continue
        details = json.loads((library / clip["trajectory_file"]).with_name("metadata.json").read_text("utf-8"))
        manifest_path = Path(details["source_directory"]) / "manifest.json"
        if not manifest_path.exists():
            skipped.append({"clip_id": clip_id, "reason": "source_manifest_unavailable"})
            continue
        source = json.loads(manifest_path.read_text("utf-8-sig"))
        history = ControlHistory(read_jsonl(library / clip["control_file"]), source["control_channels"], observation_config)
        profiles[clip["session_id"]] = history.fields
        rows = load_rows(library / clip["trajectory_file"])
        times = [float(r["t_s"]) for r in rows]
        for seq, prior in anchors.items():
            as_of = prior["as_of_s"]
            start, end = bisect_left(times, as_of - observation_config.history_s), bisect_right(times, as_of)
            state_rows = rows[start:end]
            if not state_rows or as_of - float(state_rows[0]["t_s"]) < 29.5:
                continue
            context = json.loads(original[prior["split"]][prior["split_row"]]["prompt"][-1]["content"])
            context.pop("question")
            window = history.window(as_of)
            context = build_observation(context, state_rows, history, window)
            anchor_key = (clip_id, seq)
            observations[anchor_key] = context
            for task, field, question, expected in questions(history, window, state_rows, context):
                candidates.append({"id": f"{clip_id}:{seq}:joint-v1:{task}:{field}",
                                   "split": prior["split"], "session_id": prior["session_id"],
                                   "date_group": prior["date_group"], "clip_id": clip_id, "source_seq": seq,
                                   "as_of_s": as_of, "input_start_s": min(float(state_rows[0]["t_s"]), window["source_start_s"] or as_of),
                                   "input_end_s": max(float(state_rows[-1]["t_s"]), window["source_end_s"] or as_of),
                                   "trajectory_file": clip["trajectory_file"], "control_file": clip["control_file"],
                                   "control_start_s": window["source_start_s"], "control_end_s": window["source_end_s"],
                                   "task": task, "field": field, "question": question, "expected": expected,
                                   "label_source": "deterministic_normalized_raw_controls_and_recorded_states",
                                   "question_origin": "constructed_observation_question_not_recorded_dialogue",
                                   "observation_version": OBSERVATION_VERSION})
        print(f"Prepared {clip_id}: {len(anchors)} existing anchors", flush=True)
    budgets = {"train": dict(zip(TASKS, (config.train_change, config.train_timing, config.train_command, config.train_joint))),
               "validation": dict.fromkeys(TASKS, config.validation_per_task), "test": dict.fromkeys(TASKS, config.test_per_task)}
    selected = {s: choose([m for m in candidates if m["split"] == s], budgets[s], config) for s in original}
    output.mkdir(parents=True)
    provenance, examples, inventory, counts = [], {}, [], {}
    with (output / "provenance.jsonl").open("w", encoding="utf-8") as metadata:
        for split, rows in original.items():
            records = [(row, dict(m)) for m in sorted((m for m in meta if m["split"] == split), key=lambda m: m["split_row"])
                       for row in [rows[m["split_row"]]]]
            for item in selected[split]:
                context = observations[(item["clip_id"], item["source_seq"])]
                sample = {"prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                                     {"role": "user", "content": dumps({"question": item["question"], **context})}],
                          "completion": [{"role": "assistant", "content": dumps(item["expected"])}]}
                records.append((sample, {k: v for k, v in item.items() if k != "question"}))
                examples.setdefault(item["task"] + ":" + bucket(item), {"provenance": records[-1][1], "sample": sample})
                inventory.append({k: item[k] for k in ("id", "split", "session_id", "clip_id", "source_seq", "as_of_s", "task", "field", "trajectory_file", "control_file")} | {"label_class": bucket(item)})
            # Leave the original held-out rows in their original order as a benchmark prefix.
            if split == "train":
                random.Random(config.seed).shuffle(records)
            counts[split] = len(records)
            with (output / (split + ".jsonl")).open("w", encoding="utf-8") as handle:
                for index, (sample, item) in enumerate(records):
                    item = {**item, "split_row": index}
                    provenance.append(item)
                    handle.write(dumps(sample) + "\n")
                    metadata.write(dumps(item) + "\n")
    report = {"candidate_counts": {s: dict(Counter(m["task"] for m in candidates if m["split"] == s)) for s in original},
              "budgets": budgets, "selected_counts": {s: dict(Counter(m["task"] for m in selected[s])) for s in original},
              "selected_classes": {s: {task: dict(Counter(bucket(m) for m in selected[s] if m["task"] == task)) for task in TASKS} for s in original},
              "budget_shortfalls": {s: {t: budgets[s][t] - sum(m["task"] == t for m in selected[s]) for t in TASKS} for s in original},
              "skipped_clips": skipped,
              "covered_training_sessions": sorted({m["session_id"] for m in selected["train"]}),
              "uncovered_training_sessions": sorted({m["session_id"] for m in meta if m["split"] == "train"} - {m["session_id"] for m in selected["train"]})}
    save(output / "sampling_report.json", report)
    save(output / "examples.json", examples)
    save(output / "source_control_profiles.json", profiles)
    save(output / "excluded_questions.json", {"skipped_clips": skipped, "source": str(frozen / "excluded_questions.json")})
    write_csv(output / "selected_examples.csv", inventory)
    save(output / "manifest.json", {
        "schema_version": 2, "contract_version": "state-qa-v2", "task_extension": EXTENSION_VERSION,
        "dataset_version": "vr_joint_v1", "observation_version": OBSERVATION_VERSION,
        "source_library": str(library.resolve()), "frozen_state_dataset": str(frozen.resolve()),
        "config": asdict(config), "observation_config": asdict(observation_config), "counts": counts,
        "original_state_examples_unchanged": {s: len(v) for s, v in original.items()},
        "heldout_state_prefix_unchanged": True, "split_groups": old_manifest["split_groups"],
        "task_counts": {s: dict(Counter(m["task"] for m in provenance if m["split"] == s)) for s in original},
        "token_lengths_verified": False, "runtime_integration": "offline_only",
        "training_scope": "One Qwen adapter: state, control and joint observation QA; no policy or intent targets",
        "autopilot_feedback": "Not inferred. Current dataset does not supervise mode/target adoption or surface arrival.",
    })
    print(dumps({"counts": counts, "new_examples": report["selected_counts"],
                 "new_training_sessions": len(report["covered_training_sessions"]),
                 "uncovered_training_sessions": report["uncovered_training_sessions"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.library, args.frozen, args.output, DatasetConfig())


if __name__ == "__main__":
    main()
