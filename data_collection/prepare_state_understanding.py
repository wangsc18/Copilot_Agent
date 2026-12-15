"""Prepare causal state-reading SFT data and separate, unreviewed skill cases."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import copy
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_core.live_state_summary import LIVE_FIELDS
from agent_core.navigation_context import build_navigation_context
from tools.flight_skill_lab import check_case
from training.state_understanding.protocol import CONTRACT_VERSION, complete_label, temporal_pattern


SYSTEM_PROMPT = (
    "你是模拟飞行副驾驶。只依据提供的当前读数和历史摘要回答状态问题，不执行操纵。"
    "输出一个JSON对象，包含status（known或unknown）、answer（简短中文）、facts（问题要求的事实）。"
    "不输出思维过程。时间偏移以当前为0，负数表示之前。净变化不代表全程单调变化；"
    "空速不等于地速，指示高度不等于几何高度。缺失信息为unknown；已知信号无效为known且false。"
    "未保留完整轨迹只影响过程顺序判断，不妨碍读取有效的当前值、净变化和极值。"
    "问题中的示例目标是计算条件，不代表学员原本的任务。"
)
LABELS = {"altitude_ft": "指示高度", "airspeed_kts": "指示空速", "ground_speed_kts": "地速",
          "vertical_speed_fpm": "垂直速度", "pitch_deg": "俯仰角", "roll_deg": "有符号坡度角",
          "heading_magnetic_deg": "磁航向", "throttle_cmd": "油门指令"}
TASKS = ("current", "net_change", "extrema", "temporal_pattern", "peak_order", "target_gap", "navigation", "current")
PRIMARY = ("altitude_ft", "airspeed_kts", "roll_deg", "pitch_deg", "vertical_speed_fpm", "ground_speed_kts", "heading_magnetic_deg", "throttle_cmd")
PATTERNS = {"increasing": "总体上升，无显著反向变化", "decreasing": "总体下降，无显著反向变化",
            "stable": "变化在指定容差以内", "increase_then_decrease": "先上升后下降",
            "decrease_then_increase": "先下降后上升", "complex": "完整轨迹呈复杂变化，不属于稳定、单向变化或一次简单转折",
            "unknown": "轨迹信息不足，无法判断变化模式"}


@dataclass(frozen=True)
class BuildConfig:
    history_s: float = 30.0
    minimum_coverage_s: float = 29.5
    step_s: float = 10.0
    max_anchors_per_clip: int = 180
    future_review_s: float = 10.0
    validation_dates: tuple[str, ...] = ("20260907",)
    test_dates: tuple[str, ...] = ("20261015",)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(row, key):
    text = row.get(key)
    if text is None or text == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def signal_values(rows, field):
    source = {"ground_speed_kts": "ground_speed_mps", "throttle_cmd": "control_throttle_1"}.get(field, field)
    values = np.array([number(row, source) for row in rows], dtype=float)
    if field == "ground_speed_kts":
        values *= 3600 / 1852
    elif field == "airspeed_kts":
        values[values < 0] = np.nan
    elif field == "heading_magnetic_deg" and np.isfinite(values).all():
        values = np.degrees(np.unwrap(np.radians(values)))
    return values


def split_for(session_id, config):
    day = session_id[:8]
    if day in config.test_dates:
        return "test"
    if day in config.validation_dates:
        return "validation"
    return "train"


def context_for(frame, current):
    nav_values = {k: number(current, k) for k in current if
                  k.startswith(("nav", "adf", "gps", "ils", "hsi"))}
    instruments = {k: number(current, k) for k in ("on_ground", "agl_m", "engine_rpm_1",
                   "fuel_flow_kg_sec_1", "stall_warning_ratio", "sim_speed_actual")}
    evidence = copy.deepcopy(frame["temporal_evidence"])
    # Session identity and offline, potentially future-dependent phase tags are not model inputs.
    evidence.pop("source", None)
    return {"temporal_evidence": evidence, "current_instruments": instruments,
            "navigation": build_navigation_context(nav_values)}


def reply(status, answer, **facts):
    return {"status": status, "answer": answer, "facts": facts}


def make_qa(kind, field, rows, context, anchor_number):
    evidence = context["temporal_evidence"]["windows"][1]
    sig = evidence["signals"][field]
    values = signal_values(rows, field)
    times = np.array([float(r["t_s"]) for r in rows])
    times -= context["temporal_evidence"]["end_timestamp_s"]
    tolerance, unit, label = LIVE_FIELDS[field][2], LIVE_FIELDS[field][0], LABELS[field]
    valid = np.isfinite(values).all()
    key = {"current": "当前读数", "net_change": "净变化", "extrema": "极值与发生时间",
           "temporal_pattern": "变化顺序"}.get(kind)
    question = f"请报告过去30秒{label}的{key}。" if key else ""
    if kind == "current":
        question = f"现在的{label}是多少？只报告可用读数。"
        if not np.isfinite(values[-1]):
            return question, reply("unknown", f"当前{label}读数不可用。", field=field, value=None, unit=unit)
        value = float(values[-1] % 360 if field == "heading_magnetic_deg" else values[-1])
        assert sig["current"] is not None
        error = (float(sig["current"]) - value + 180) % 360 - 180 if field == "heading_magnetic_deg" else sig["current"] - value
        assert abs(error) <= .0011
        return question, reply("known", f"当前{label}为{value:.1f} {unit}。", field=field, value=round(value, 3), unit=unit)
    if kind in {"net_change", "extrema", "temporal_pattern"} and not valid:
        return question, reply("unknown", f"该窗口的{label}数据不完整，无法确定{key}。", field=field, reason="incomplete_signal")
    if kind == "net_change":
        value = round(float(values[-1] - values[0]), 3)
        assert math.isclose(sig["delta"], value, abs_tol=.0011)
        trend = "increase" if value > tolerance else "decrease" if value < -tolerance else "small_net_change"
        return question, reply("known", f"{label}净变化为{value:+.1f} {unit}，不代表全程单调变化。",
                               field=field, delta=round(value, 3), net_direction=trend, unit=unit)
    if kind == "extrema":
        if np.ptp(values) <= 2 * tolerance:
            return None
        low, high = int(np.argmin(values)), int(np.argmax(values))
        facts = {"min": round(float(values[low]), 3), "max": round(float(values[high]), 3),
                 "min_at_s": round(float(times[low]), 3), "max_at_s": round(float(times[high]), 3)}
        assert all(math.isclose(sig[k], v, abs_tol=.0011) for k, v in facts.items())
        return question + "用相对当前的秒数表示时间，相同极值取第一次。", reply("known",
            f"{label}最低{values[low]:.1f}，在{abs(times[low]):.1f}秒前；最高{values[high]:.1f}，在{abs(times[high]):.1f}秒前。",
            field=field, unit=unit, **facts)
    if kind == "temporal_pattern":
        if not sig["trajectory_complete"]:
            return question, reply("unknown", "摘要未保留完整变化轨迹，不能只用净变化或极值推断顺序。",
                                   field=field, pattern="unknown", reason="trajectory_not_available")
        pattern = temporal_pattern(np.round(values, 3), tolerance)
        segments = sig["segments"]
        levels = [segments[0][2]] + [s[3] for s in segments]
        visible_pattern = temporal_pattern(levels, tolerance)
        if pattern != visible_pattern:
            return None
        return question, reply("known", PATTERNS[pattern] + "。",
                               field=field, pattern=pattern)
    if kind == "peak_order":
        altitude, roll = signal_values(rows, "altitude_ft"), signal_values(rows, "roll_deg")
        question = "过去30秒，指示高度峰值和有符号坡度角峰值哪个先发生？相差不超过1秒视为同时；高度范围不超过10ft或坡度范围不超过2deg时，回答不适用。"
        if not np.isfinite(altitude).all() or not np.isfinite(roll).all():
            return question, reply("unknown", "数据不完整，无法比较两个峰值的先后。", order="unknown")
        if np.ptp(np.round(altitude, 3)) <= 10 or np.ptp(np.round(roll, 3)) <= 2:
            return question, reply("known", "变化幅度不足，峰值顺序比较不适用。", order="not_applicable")
        at, rt = float(times[np.argmax(altitude)]), float(times[np.argmax(roll)])
        order = "together" if abs(at - rt) <= 1 else "altitude_first" if at < rt else "roll_first"
        text = {"together": "两个峰值发生时间相差不超过1秒。", "altitude_first": "指示高度峰值先发生。", "roll_first": "有符号坡度角峰值先发生。"}[order]
        return question, reply("known", text, order=order, altitude_max_at_s=round(at, 3), roll_max_at_s=round(rt, 3))
    if kind == "target_gap":
        field, unit = "altitude_ft", "ft"
        value = signal_values(rows, field)[-1]
        target = (1500, 3000, 6000)[anchor_number % 3]
        question = f"假设目标指示高度是{target}英尺，当前比目标高还是低，差多少？这里只比较数值，不要求操纵。"
        if not np.isfinite(value):
            return question, reply("unknown", "当前指示高度不可用，无法计算差值。", target=target, difference=None, unit=unit)
        delta = float(value - target)
        direction = "above" if delta > 5 else "below" if delta < -5 else "within_5ft"
        return question, reply("known", f"当前指示高度减去目标为{delta:+.1f}英尺。", target=target,
                               difference=round(delta, 3), relation=direction, unit=unit)
    if kind == "navigation":
        current = rows[-1]
        receiver = ("nav1", "nav2")[anchor_number % 2]
        question = f"{receiver.upper()}当前横向导航信号是否有效？仅在电源和接收信号都有效时报告横向偏差。"
        power, signal = number(current, receiver + "_power"), number(current, receiver + "_horizontal_signal")
        available = False if power == 0 or signal == 0 else True if power is not None and power > 0 and signal is not None and signal != 0 else None
        deviation = number(current, receiver + "_lateral_deviation_dots") if available else None
        nav = context["navigation"][receiver]
        assert nav["horizontal_signal_valid"] == available
        text = "信号有效" if available is True else "信号无效，不能使用横向偏差" if available is False else "缺少有效性信息，无法确认信号"
        return question, reply("known" if available is not None else "unknown", receiver.upper() + text + "。",
                               receiver=receiver, signal_valid=available, lateral_deviation_dots=round(deviation, 3) if deviation is not None else None)
    raise ValueError(kind)


def selected_frames(path, config):
    frames, next_time = [], -math.inf
    with path.open(encoding="utf-8") as f:
        for line in f:
            frame = json.loads(line)
            window = frame["temporal_evidence"]["windows"][1]
            if frame["t_s"] >= next_time and window["coverage_s"] >= config.minimum_coverage_s and window["max_gap_s"] <= 1:
                frames.append(frame)
                next_time = frame["t_s"] + config.step_s
    if len(frames) > config.max_anchors_per_clip:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, config.max_anchors_per_clip, dtype=int)]
    return frames


def policy_case(kind, context, current, provenance):
    altitude = number(current, "altitude_ft")
    heading = number(current, "heading_magnetic_deg")
    if heading is None or altitude is None:
        return None
    on_ground, agl = number(current, "on_ground"), number(current, "agl_m")
    if kind == "takeoff":
        if on_ground != 1 or number(current, "ground_speed_mps") is None or number(current, "ground_speed_mps") > 20:
            return None
        case = json.loads((ROOT / "policy_templates/flight_skills/takeoff_hold.json").read_text("utf-8"))
        target = round(altitude / 100) * 100 + 1000
        for stage in case["policy"]["stages"]:
            for skill in stage["skills"]:
                if "heading_deg" in skill["params"]:
                    skill["params"]["heading_deg"] = round(heading % 360, 2)
                if skill["skill"] == "altitude_capture":
                    skill["params"]["altitude_ft"] = target
        case["acceptance"]["targets"][0]["value"] = target
        request = f"起飞并爬升到指示高度{target:.0f}英尺，之后保持。"
    else:
        if on_ground != 0 or agl is None or agl < 150:
            return None
        target = round(altitude / 100) * 100 + (300 if kind == "climb" else -200 if kind == "descend" else 0)
        hdg = round((heading + (30 if kind == "turn" else 0)) % 360, 2)
        request = (f"保持指示高度{target:.0f}英尺，磁航向改为{hdg:.2f}度。" if kind == "turn" else
                   f"{'爬升' if kind == 'climb' else '下降'}到指示高度{target:.0f}英尺并保持，维持当前磁航向。")
        case = {"case_version": 1, "status": "candidate", "duration_s": 180,
                "initial_conditions": [{"field": "on_ground_any", "op": "eq", "value": 0}],
                "acceptance": {"terminal_stage": "capture", "window_s": 15, "minimum_fraction": .9,
                               "targets": [{"field": "altitude_ft", "value": target, "tolerance": 100},
                                           {"field": "heading_magnetic_deg", "value": hdg, "tolerance": 5}]},
                "policy": {"schema_version": 3, "update": "replace", "initial_stage": "capture", "review_after_s": 60,
                           "stages": [{"id": "capture", "intent": request, "transitions": [], "skills": [
                               {"skill": "heading_hold", "params": {"heading_deg": hdg}},
                               {"skill": "altitude_capture", "params": {"altitude_ft": target, "max_vs_fpm": 500}},
                               {"skill": "airspeed_hold", "params": {"airspeed_kts": 75, "via": "throttle"}}]}]}}
    case["policy"]["objective"] = request
    case["policy"]["user_targets"] = [
        {"stage_id": stage["id"], "skill": skill["skill"], "param": param, "value": value,
         "source_text": request, "basis": "absolute"}
        for stage in case["policy"]["stages"] for skill in stage["skills"] for param, value in skill["params"].items()
        if param == "altitude_ft" or (kind == "turn" and param == "heading_deg")]
    case.update(description="Constructed instruction on a real observed state; NOT recovered pilot intent.",
                request=request, observation=context, provenance=provenance,
                target_origin="authored_test_instruction", eligible_for_sft=False,
                validation={"schema": "passed", "user_target_binding": "passed", "flight_rollout": "not_run", "instructor_review": "pending"})
    check_case(case)
    return case


def build(library, output, config, cohort=None):
    original = {}
    if cohort is not None:
        with (cohort / "provenance.jsonl").open(encoding="utf-8") as source:
            original = {row["id"]: row for line in source if (row := json.loads(line))}
    catalog = load_rows(library / "priority_flight_and_ground.csv")
    output.mkdir(parents=True, exist_ok=False)
    (output / "policy_cases").mkdir()
    files = {key: (output / (key + ".jsonl")).open("w", encoding="utf-8") for key in ("train", "validation", "test", "provenance", "policy_review")}
    counts, tasks, statuses, skipped, groups, examples, cases = Counter(), {}, Counter(), Counter(), {}, {}, {}
    characters, anchors, reviews = [], 0, 0
    emitted, revised, excluded = set(), Counter(), []
    try:
        for clip in catalog:
            split = split_for(clip["session_id"], config)
            groups[clip["session_id"]] = {"split": split, "date_group": clip["session_id"][:8]}
            rows = load_rows(library / clip["trajectory_file"])
            times = [float(r["t_s"]) for r in rows]
            frames = selected_frames(library / clip["summary_file"], config)
            clip_reviews = 0
            for i, frame in enumerate(frames):
                end = bisect_right(times, frame["t_s"])
                start = bisect_left(times, frame["t_s"] - config.history_s)
                history = rows[start:end]
                assert history and float(history[-1]["t_s"]) <= frame["t_s"]
                assert len(history) == frame["temporal_evidence"]["windows"][1]["n_samples"]
                context = context_for(frame, history[-1])
                provenance = {"clip_id": clip["clip_id"], "session_id": clip["session_id"], "split": split,
                              "date_group": clip["session_id"][:8], "as_of_s": frame["t_s"],
                              "input_start_s": float(history[0]["t_s"]), "input_end_s": float(history[-1]["t_s"]),
                              "source_seq": frame["seq"], "trajectory_file": clip["trajectory_file"]}
                anchors += 1
                for offset in (0, 3):
                    kind = TASKS[(i + offset) % len(TASKS)]
                    field = PRIMARY[(i // len(TASKS) + offset) % len(PRIMARY)]
                    record_id = f"{clip['clip_id']}:{frame['seq']}:{offset}:{kind}"
                    if cohort is not None and record_id not in original:
                        continue
                    result = make_qa(kind, field, history, context, i)
                    if result is None:
                        skipped[kind] += 1
                        excluded.append({"id": record_id, "split": split, "task": kind,
                                         "reason": "raw_and_visible_pattern_disagree_or_low_variation"})
                        continue
                    question, answer = result
                    answer = complete_label(kind, answer)
                    emitted.add(record_id)
                    if original:
                        assert original[record_id]["split"] == split
                        if original[record_id]["expected"] != answer:
                            revised[kind] += 1
                    sample = {"prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                                         {"role": "user", "content": dumps({"question": question, **context})}],
                              "completion": [{"role": "assistant", "content": dumps(answer)}]}
                    files[split].write(dumps(sample) + "\n")
                    files["provenance"].write(dumps({"id": record_id, "split_row": counts[split], **provenance,
                        "task": kind, "field": field, "expected": answer, "label_source": "deterministic_raw_measurements",
                        "question_origin": "constructed_state_question_not_recorded_dialogue"}) + "\n")
                    counts[split] += 1
                    tasks.setdefault(split, Counter())[kind] += 1
                    statuses[split + ":" + answer["status"]] += 1
                    characters.append(len(dumps(sample)))
                    examples.setdefault(kind, {"provenance": provenance, "question": question, "answer": answer})
                for kind in ("takeoff", "climb", "descend", "turn"):
                    if kind == "takeoff" and clip["category"] != "takeoff_and_airborne":
                        continue
                    if kind not in cases:
                        case = policy_case(kind, context, history[-1], provenance)
                        if case:
                            save(output / "policy_cases" / (kind + ".json"), case)
                            cases[kind] = case["validation"]
                if "airborne" in clip["category"] and clip_reviews < 2:
                    future_end = bisect_right(times, frame["t_s"] + config.future_review_s)
                    future = rows[end:future_end]
                    if not future or float(future[-1]["t_s"]) - frame["t_s"] < 9.5:
                        continue
                    observation = {"context": context, "user_instruction": None, "previous_policy": None}
                    supervision = {"future_start_s": float(future[0]["t_s"]), "future_end_s": float(future[-1]["t_s"]),
                        "observed_next_state": {k: number(future[-1], k) for k in ("altitude_ft", "airspeed_kts", "roll_deg", "pitch_deg")},
                        "observed_control_ranges": {k: {"min": min(v), "max": max(v)}
                            for k in ("control_pitch_input", "control_roll_input", "control_rudder_input", "control_throttle_1")
                            if (v := [number(r, k) for r in future if number(r, k) is not None])}}
                    files["policy_review"].write(dumps({"id": clip["clip_id"] + f":review:{clip_reviews}",
                        **provenance, "input": observation, "supervision_only": supervision, "policy_target": None,
                        "eligible_for_sft": False, "review_reason": "Pilot task, intent and skill-policy target are not observed."}) + "\n")
                    clip_reviews += 1
                    reviews += 1
            print(f"{split}: {clip['clip_id']} / {len(frames)} anchors", flush=True)
    finally:
        for f in files.values():
            f.close()
    date_splits = {}
    for item in groups.values():
        date_splits.setdefault(item["date_group"], set()).add(item["split"])
    assert all(len(v) == 1 for v in date_splits.values())
    assert all(counts.get(key, 0) for key in ("train", "validation", "test"))
    manifest = {"schema_version": 2, "contract_version": CONTRACT_VERSION,
                "source_library": str(library.resolve()), "config": asdict(config),
                "cohort_source": str(cohort) if cohort else None,
                "cohort_source_count": len(original), "revised_label_rows_by_task": dict(revised),
                "counts": dict(counts), "task_counts": tasks, "answer_status_counts": dict(statuses),
                "source_clips": len(catalog), "source_sessions": len(groups), "anchors": anchors,
                "split_groups": groups, "skipped_ambiguous_or_low_variation": dict(skipped),
                "policy_review_rows": reviews, "policy_case_validation": cases,
                "maximum_record_characters": max(characters), "token_lengths_verified": False,
                "causality": "Inputs use samples <= as_of_s. No phase_candidate, future state, instructor outcome, source ID or file path in model prompts.",
                "split_scope": "Acquisition date groups; participant identity unavailable, not a cross-participant benchmark.",
                "training_scope": "State understanding only. Neither reviewed flight-policy SFT nor DPO.",
                "nav_scope": "NAV1/2 validity/readout examples only; not full VOR/ILS/GPS procedure training.",
                "training_started": False, "model_inference_run": False}
    save(output / "manifest.json", manifest)
    if cohort is not None:
        assert set(original) - emitted == {row["id"] for row in excluded}
    save(output / "excluded_questions.json", excluded)
    save(output / "examples.json", examples)
    save(output / "training_recipe.json", {
        "status": "proposal_not_executed", "model": "Qwen/Qwen3-8B", "method": "LoRA_SFT",
        "trainable": "LoRA adapters only; base weights, embeddings and lm_head frozen",
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": .05, "bias": "none", "task_type": "CAUSAL_LM",
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "data_format": "conversational_prompt_completion", "completion_only_loss": True,
        "chat_template_kwargs": {"enable_thinking": False}, "packing": False,
        "learning_rate": .0001, "num_train_epochs": 1, "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16, "max_length": None,
        "required_before_training": ["Choose CUDA-capable training environment and precision/quantization for available VRAM.",
            "Reuse the server environment and the packaged requirements; this runner does not require TRL or datasets.",
            "Apply the actual Qwen tokenizer/chat template, check completion masks and lengths; never silently truncate answers.",
            "Measure base-model performance on validation first; reserve test labels from tuning."],
        "sources": ["https://huggingface.co/Qwen/Qwen3-8B", "https://huggingface.co/docs/peft/en/package_reference/lora",
                    "https://huggingface.co/docs/trl/en/sft_trainer"]})
    text = ["# 状态理解微调数据 v2", "", f"训练 {counts['train']} 条，验证 {counts['validation']} 条，测试 {counts['test']} 条。",
        "协议：" + CONTRACT_VERSION + "。完整复杂轨迹为known/complex；缺少过程信息才为unknown。",
        "使用v1相同候选ID及日期分组；原始轨迹与可见摘要分类不一致的问题记录于excluded_questions.json，不混入训练。",
        "", "## 微调对象", "", "顶层 Qwen3-8B 的 LoRA 增量参数。冻结基础权重，训练注意力和 MLP 线性层的适配器。",
        "目标是读取真实摘要、比较数值、理解时序及承认缺失信息，不训练自动驾驶、Jev 或状态到操纵模型。",
        "只对 assistant completion 计算损失；使用非思考模式。training_recipe.json 是待配置训练环境的建议，不是已完成训练。",
        "", "## 文件", "", "- train/validation/test.jsonl：prompt/completion 格式，可供支持该格式的 SFT 工具读取。",
        "- provenance.jsonl：按 split_row 回溯来源、时间、答案计算方法；这些字段不进模型输入。",
        "- examples.json：每种任务的中文问题和答案示例。",
        "- policy_review.jsonl：真实过去输入与独立保存的未来监督；策略 target 为空，不进 SFT。",
        "- policy_cases/*.json：真实状态加人为构造指令的技能候选，兼容 tools/flight_skill_lab.py check。",
        "", "## 数据边界", "", "只使用本次优先清单的25段，不混入旧26段或尚待复核的其他片段。",
        "验证日期为20260907，测试日期为20261015；同日所有来源保持同一分组。学员身份未知，不能声称跨学员泛化。",
        "训练不读取未来状态，不把离线阶段标签、默认任务文字或学员后来的行为当作正确决策。",
        "问题由脚本构造，答案依据原始观测计算；这不是实际教员对话。导航任务只覆盖NAV1/2信号有效性和读数。",
        "各分组应按任务类型、已知/未知答案分别评估；少量验证/测试日期不足以证明可部署性。",
        "", "## 策略验证边界", "", "技能候选已通过现有schema和场景结构检查，尚未进行X-Plane闭环试飞和教官审核。",
        "构造指令不是恢复出的学员意图；实际任务、既有策略和评价缺失的真实片段保持待审状态。",
        "", "## 开始训练前", "", "先选定训练设备、安装训练依赖并检查实际token长度，再记录基座模型测试结果。",
        "本次没有下载模型、修改在线agent或调用模型训练。"]
    (output / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(dumps({"counts": counts, "anchors": anchors, "policy_review_rows": reviews, "policy_cases": list(cases)}))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, help="Existing prepared dataset whose sample IDs and splits must be preserved")
    args = parser.parse_args()
    build(args.library, args.output, BuildConfig(), cohort=args.cohort)


if __name__ == "__main__":
    main()
