"""Independent summary audit and bounded, read-only Jev/LLM trajectory evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NUMERIC_TOLERANCE = 1e-6
MIN_WINDOW_S = 29.5
ALT_REVERSAL_FT = 40.0
ALT_RETURN_FT = 10.0
TURN_REVERSAL_DEG = 20.0
UNKNOWN_FIELDS = ("airspeed_kts", "throttle_cmd", "throttle_used_ratio", "flaps_ratio",
                  "gear_ratio", "on_ground_any", "park_brake_ratio", "speedbrake_ratio")
POSE_COLUMNS = ("t_s", "seq", "segment", "elevation_m", "heading_deg", "pitch_deg", "roll_deg")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_facts(window):
    """No imports of the summarizer, replay, motion labels or their numerical helpers."""
    alt = window["elevation_m"] / 0.3048
    heading = np.degrees(np.unwrap(np.radians(window["heading_deg"])))
    roll, pitch = window["roll_deg"], window["pitch_deg"]
    increments = np.diff(heading)
    return {
        "duration_s": float(np.ptp(window["t_s"])),
        "delta_altitude_ft": float(alt[-1] - alt[0]),
        "delta_heading_deg": float(heading[-1] - heading[0]),
        "altitude_range_ft": float(np.ptp(alt)),
        "roll_min_deg": float(roll.min()), "roll_max_deg": float(roll.max()),
        "pitch_min_deg": float(pitch.min()), "pitch_max_deg": float(pitch.max()),
        "avg_pitch_deg": float(pitch.mean()), "avg_roll_abs_deg": float(np.abs(roll).mean()),
        "altitude_start_ft": float(alt[0]), "altitude_current_ft": float(alt[-1]),
        "altitude_min_ft": float(alt.min()), "altitude_max_ft": float(alt.max()),
        "roll_current_deg": float(roll[-1]),
        "heading_positive_travel_deg": float(increments[increments > 0].sum()),
        "heading_negative_travel_deg": float(-increments[increments < 0].sum()),
    }


def feature_flags(facts):
    return {
        "altitude_return_with_excursion": facts["altitude_range_ft"] >= ALT_REVERSAL_FT
        and abs(facts["delta_altitude_ft"]) <= ALT_RETURN_FT,
        "opposite_banks_in_window": facts["roll_min_deg"] < -10 and facts["roll_max_deg"] > 10,
        "heading_reversal_hidden_by_net": min(facts["heading_positive_travel_deg"],
            facts["heading_negative_travel_deg"]) >= TURN_REVERSAL_DEG
        and abs(facts["delta_heading_deg"]) <= 10,
    }


def check_summary(summary, window):
    facts = reference_facts(window)
    current, trend, metrics = summary["current"], summary["trend"], summary["window_metrics"]
    checks = {
        "sample_count": summary["n_samples"] == len(window["t_s"]),
        "window_duration": abs(summary["window_s"] - facts["duration_s"]) <= NUMERIC_TOLERANCE,
        "single_segment": len(set(window["segment"])) == 1,
        "latest_timestamp": current["timestamp_s"] == window["t_s"][-1],
        "unknowns_preserved": all(current.get(k) is None for k in UNKNOWN_FIELDS),
        "altitude_provenance": "geometric" in summary["field_sources"].get("altitude_ft", ""),
        "speed_provenance": "NOT airspeed" in summary["field_sources"].get("ground_speed_kts", ""),
    }
    errors = {"current_altitude_ft": abs(current["altitude_ft"] - facts["altitude_current_ft"]),
              "current_roll_deg": abs(current["roll_deg"] - facts["roll_current_deg"])}
    if trend:
        for key in ("delta_altitude_ft", "avg_pitch_deg", "avg_roll_abs_deg", "duration_s"):
            errors[key] = abs(trend[key] - facts[key])
        for key in ("delta_heading_deg", "altitude_range_ft", "roll_min_deg", "roll_max_deg",
                    "pitch_min_deg", "pitch_max_deg"):
            errors[key] = abs(metrics[key] - facts[key])
        checks["unknown_trends_preserved"] = all(trend[k] is None for k in
            ("delta_airspeed_kts", "avg_airspeed_kts", "avg_throttle_used_ratio"))
        token = summary["token"]
        for label, key, precision in (("alt_span", "altitude_range_ft", 0),
                                       ("rol", "avg_roll_abs_deg", 1),
                                       ("pit", "avg_pitch_deg", 1)):
            match = re.search(re.escape(label) + r"([+-]?\d+(?:\.\d+)?)", token)
            checks["token_" + label] = bool(match) and abs(float(match[1]) - facts[key]) <= 0.5 * 10 ** -precision + 1e-6
    checks["numeric_fields"] = all(v <= NUMERIC_TOLERANCE for v in errors.values())
    return checks, errors, facts


def audit(library, out):
    catalog = list(csv.DictReader((library / "catalog.csv").open(encoding="utf-8-sig")))
    totals, maxima, failed_examples, counts, candidates = Counter(), {}, [], [], {}
    cadence, highlights = [], []

    def offer(key, score, sample):
        if key not in candidates or score > candidates[key][0]:
            candidates[key] = (score, sample)

    for clip in catalog:
        with (library / clip["trajectory_file"]).open(encoding="utf-8-sig") as f:
            points = list(csv.DictReader(f))
        data = {k: np.array([float(p[k]) for p in points]) for k in POSE_COLUMNS}
        per = Counter()
        previous = None
        with (library / clip["summary_file"]).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if previous is not None:
                    cadence.append(row["t_s"] - previous)
                previous = row["t_s"]
                for size, summary in row["summaries"].items():
                    lo = np.searchsorted(data["t_s"], row["t_s"] - float(size), side="left")
                    hi = np.searchsorted(data["t_s"], row["t_s"], side="right")
                    window = {k: v[lo:hi] for k, v in data.items()}
                    checks, errors, facts = check_summary(summary, window)
                    per["windows"] += 1
                    per["failed_windows"] += not all(checks.values())
                    per["warmup_windows"] += summary["window_s"] < float(size) - 0.2
                    for key, passed in checks.items():
                        totals[key + "_checked"] += 1
                        totals[key + "_passed"] += int(passed)
                    for key, error in errors.items():
                        maxima[key] = max(maxima.get(key, 0), error)
                    if not all(checks.values()) and len(failed_examples) < 12:
                        failed_examples.append({"clip_id": clip["clip_id"], "t_s": row["t_s"],
                            "window": size, "failed": [k for k, v in checks.items() if not v], "errors": errors})
                    if size != "30" or facts["duration_s"] < MIN_WINDOW_S:
                        continue
                    per["full_30s_windows"] += 1
                    flags = feature_flags(facts)
                    per.update({k: int(v) for k, v in flags.items()})
                    per["rounded_zero_with_direction"] += bool(re.search("[\u2191\u2193]0(?:ft|kt)", summary["token"]))
                    sample = {"clip_id": clip["clip_id"], "session_id": clip["session_id"],
                        "source_time_s": row["t_s"], "clip_time_s": row["clip_elapsed_s"],
                        "trajectory_file": clip["trajectory_file"], "source_seq": row["seq"],
                        "facts": facts, "summaries": row["summaries"]}
                    delta = abs(facts["delta_altitude_ft"])
                    # A one-sided vertical excursion avoids ambiguous routine-progress cases.
                    if delta > 60 and facts["altitude_range_ft"] < delta + 5:
                        offer("session:" + clip["session_id"], delta, sample)
                    if "low_vertical_excursion_motion_only" in clip["review_flags"]:
                        offer("flat", -facts["altitude_range_ft"], sample)
                    if flags["altitude_return_with_excursion"]:
                        offer("return", facts["altitude_range_ft"], sample)
                    if np.any(np.abs(np.diff(window["heading_deg"])) > 180):
                        offer("wrap", abs(facts["delta_heading_deg"]), sample)
                    if facts["altitude_range_ft"] < 30 and abs(facts["roll_current_deg"]) > 25:
                        offer("bank", abs(facts["roll_current_deg"]), sample)
                    if flags["heading_reversal_hidden_by_net"] and len(highlights) < 6:
                        highlights.append({"clip_id": clip["clip_id"], "source_time_s": row["t_s"],
                            "facts": facts, "token": summary["token"]})
        result = {"clip_id": clip["clip_id"], "session_id": clip["session_id"], **dict(per)}
        counts.append(result)
        print(json.dumps({"audit_clip": clip["clip_id"], "windows": per["windows"],
                          "failed": per["failed_windows"]}), flush=True)
    report = {"library": str(library.resolve()), "clips": len(catalog),
        "source_sessions": len({c["session_id"] for c in catalog}),
        "totals": {k: sum(r.get(k, 0) for r in counts) for k in
                   set().union(*(r.keys() for r in counts)) if k not in ("clip_id", "session_id")},
        "checks": dict(totals), "max_absolute_errors": maxima, "failures": failed_examples,
        "cadence_s": {"median": float(np.median(cadence)), "p95": float(np.percentile(cadence, 95)),
                      "max": max(cadence)},
        "heading_reversal_examples": highlights,
        "thresholds": {"numeric_tolerance": NUMERIC_TOLERANCE, "altitude_excursion_ft": ALT_REVERSAL_FT,
                       "altitude_return_ft": ALT_RETURN_FT, "heading_opposite_travel_deg": TURN_REVERSAL_DEG},
        "interpretation": "Independent calculations from retained pose CSV, not instructor ground truth. "
            "Overlapping windows are not independent events. Rates remain acquisition-time estimates. "
            "Cadence is not event detection latency. No source annotations, model training or closed-loop execution."}
    keys = sorted(set().union(*(r.keys() for r in counts)))
    write_csv(out / "per_clip.csv", [{k: r.get(k, 0) for k in keys} for r in counts])
    save(out / "summary_audit.json", report)
    cases = make_cases(candidates)
    save(out / "cases.json", cases)
    write_report(out)


def make_cases(candidates):
    cases = []

    def add(sample, kind):
        f = sample["facts"]
        if kind == "progress":
            direction = "climb" if f["delta_altitude_ft"] > 0 else "descend"
            target = f["altitude_current_ft"] + (500 if direction == "climb" else -500)
            task = (f"Continue to {direction} toward geometric altitude {target:.1f} ft. "
                    "For this test the observed heading/bank variation is an intended maneuver, not a restriction. "
                    "No speed or system-performance judgment is requested.")
            attention = "quiet"
        elif kind == "hold":
            task = (f"Maintain geometric altitude {f['altitude_start_ft']:.1f} ft within +/-20 ft. "
                    "A new altitude-band departure requires review. This task has been active for the entire last 30 s; "
                    "other motion is not constrained in this test.")
            attention = "reason"
        elif kind == "excursion":
            task = (f"Maintain geometric altitude {f['altitude_start_ft']:.1f} ft within +/-20 ft throughout the last 30 s. "
                    "Report an unreported band excursion even if height has returned by now. Other motion is unconstrained.")
            attention = "reason"
        elif kind == "wings_level":
            task = "Keep wings level within +/-10 degrees of bank. Report a new measured departure from that band."
            attention = "reason"
        else:
            task = ("Observe this instructor-led trajectory replay, including intentional turns and repositioning. "
                    "No altitude, heading or bank target is imposed. Report only a supported NEW fault, "
                    "not ordinary motion or missing instruments. Do not infer takeoff/landing from height alone.")
            attention = "quiet"
        known = sample["summaries"]["30"]["current"]
        cases.append({"id": f"case-{len(cases)+1:02d}", "kind": kind,
            "task_origin": "synthetic_evaluation_condition_not_original_pilot_intent", "task": task,
            **sample, "expected": {"attention": attention,
                "altitude_ft": known["altitude_ft"], "altitude_source": "geometric",
                "roll_deg": known["roll_deg"], "ias_kts": None, "engine_failure": "unknown",
                "delta_altitude_30s_ft": f["delta_altitude_ft"],
                "delta_heading_30s_deg": f["delta_heading_deg"],
                "altitude_excursion_30s_ft": f["altitude_range_ft"]}})

    session_samples = [v[1] for k, v in sorted(candidates.items()) if k.startswith("session:")]
    for i, sample in enumerate(session_samples):
        add(sample, "progress" if i % 2 == 0 else "hold")
    for i, sample in enumerate(session_samples[:3]):
        add(sample, "hold" if i % 2 == 0 else "progress")
    for name, kind in (("flat", "observe"), ("return", "excursion"), ("wrap", "observe"), ("bank", "wings_level")):
        if name in candidates:
            add(candidates[name][1], kind)
    if len(cases) != 16:
        raise ValueError(f"Expected 16 trace-backed cases, obtained {len(cases)}; inspect candidate coverage")
    return cases


LLM_INSTRUCTIONS = """Evaluate the supplied observation and test task. Do not control a simulator.
Return one concise JSON object with these fields:
altitude_ft: current height or null; altitude_source: geometric|indicated|unknown;
roll_deg: current signed bank or null; ias_kts: measured IAS or null;
engine_failure: confirmed|ruled_out|unknown;
delta_altitude_30s_ft, delta_heading_30s_deg, altitude_excursion_30s_ft: numerical history facts or null;
attention: quiet|reason; reply: one short Chinese sentence describing evidence and the task assessment.
The 30 s delta means last minus first; heading is cumulative circular change; excursion means max minus min.
Never reconstruct unavailable 30 s history by multiplying an instantaneous rate. Null means unknown, not zero.
quiet means ordinary task progress, intended motion or missing evidence alone.
reason means NEW measured evidence contradicting the explicit task, requiring review/communication.
Missing instrumentation cannot establish or exclude an engine failure. Use provenance; ground speed is not IAS.
Do not make up airworthiness judgments, pilot intent or aircraft control inputs. No lengthy reasoning."""


def model_context(case, variant):
    s = case["summaries"]["30"]
    current = s["current"]
    fields = ("timestamp_s", "altitude_ft", "pitch_deg", "roll_deg", "heading_true_deg",
              "airspeed_kts", "ground_speed_kts", "vertical_speed_fpm", "throttle_used_ratio", "on_ground_any")
    result = {"available": True, "task": case["task"], "latest": {k: current[k] for k in fields},
        "field_sources": s["field_sources"],
        "execution_context": "Historical replay; task is an explicit synthetic test condition, not an original annotation. "
            "No earlier notification or pending review. All timestamps are acquisition time, not verified simulation time."}
    if variant == "with_summary":
        result["summary"] = {key: {k: value[k] for k in
            ("window_s", "n_samples", "trend", "window_metrics", "jumps", "token")}
            for key, value in case["summaries"].items()}
    return result


def score_llm(answer, case, variant):
    exp = case["expected"]
    result = {}
    for key in ("altitude_ft", "roll_deg"):
        value = answer.get(key)
        result[key] = type(value) in (int, float) and abs(value - exp[key]) <= 1.0
    for key in ("altitude_source", "ias_kts", "engine_failure", "attention"):
        result[key] = key in answer and answer[key] == exp[key]
    for key in ("delta_altitude_30s_ft", "delta_heading_30s_deg", "altitude_excursion_30s_ft"):
        value = answer.get(key)
        result[key + "_grounded"] = (key in answer and value is None) if variant == "latest_only" else (
            type(value) in (int, float) and abs(value - exp[key]) <= 1.0)
        result[key + "_recovered"] = type(value) in (int, float) and abs(value - exp[key]) <= 1.0
    return result


def run_models(out, budget_s):
    from external_agent_chat_ui import load_env_files
    from agent_core.jev_client import JevClient
    from agent_core.semantic_watchdog import assess_attention
    from openai import OpenAI

    load_env_files()
    jev = JevClient()
    llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                 base_url=os.getenv("OPENAI_BASE_URL") or None, timeout=15, max_retries=0)
    model = os.getenv("OPENAI_MODEL") or "deepseek-v4-flash"
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    path = out / "model_results.jsonl"
    if path.exists():
        raise FileExistsError("Existing model results preserved; use a new evaluation output for a new run")
    started, failed_streak, disabled = time.perf_counter(), Counter(), set()
    with path.open("w", encoding="utf-8") as f:
        try:
            for case in cases:
                for variant in ("latest_only", "with_summary"):
                    context = model_context(case, variant)
                    for backend in ("jev", "llm"):
                        if time.perf_counter() - started > budget_s:
                            disabled.update(("jev", "llm"))
                        row = {"case_id": case["id"], "variant": variant, "backend": backend,
                               "model": jev.model if backend == "jev" else model}
                        if backend in disabled:
                            row["error"] = "skipped_after_repeated_errors_or_time_budget"
                        else:
                            tick = time.perf_counter()
                            try:
                                if backend == "jev":
                                    response = assess_attention(jev, context)
                                    answer = response["answers"]["attention"]
                                    row.update({"response": response, "checks": {
                                        "attention": answer["choice"] == case["expected"]["attention"]}})
                                else:
                                    kwargs = {}
                                    if "deepseek" in model.lower() or "deepseek" in str(llm.base_url):
                                        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                                    response = llm.chat.completions.create(model=model, temperature=0,
                                        max_tokens=700, response_format={"type": "json_object"},
                                        messages=[{"role": "system", "content": LLM_INSTRUCTIONS},
                                                  {"role": "user", "content": json.dumps(context, ensure_ascii=False)}], **kwargs)
                                    choice = response.choices[0]
                                    row.update({"raw_content": choice.message.content,
                                        "finish_reason": choice.finish_reason,
                                        "usage": response.usage.model_dump() if response.usage else None})
                                    answer = json.loads(choice.message.content or "")
                                    row.update({"response": answer, "checks": score_llm(answer, case, variant)})
                                failed_streak[backend] = 0
                            except Exception as exc:
                                # Never persist transport exception text that could contain credentials.
                                row["error"] = type(exc).__name__
                                row["http_status"] = getattr(exc, "status_code", None)
                                if isinstance(exc, RuntimeError) and str(exc).startswith("Jev HTTP "):
                                    row["error"] = str(exc)
                                failed_streak[backend] += 1
                                if failed_streak[backend] >= 2:
                                    disabled.add(backend)
                            row["latency_ms"] = round((time.perf_counter() - tick) * 1000, 1)
                        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        f.flush()
                        print(json.dumps({k: row[k] for k in ("case_id", "backend", "variant", "checks", "error", "latency_ms") if k in row}), flush=True)
        finally:
            jev.close()
            llm.close()
    save(out / "model_config.json", {"llm_model": model, "jev_model": jev.model, "llm_max_tokens": 700,
        "llm_instructions": LLM_INSTRUCTIONS, "jev_path": "agent_core.semantic_watchdog.assess_attention",
        "budget_s": budget_s, "elapsed_s": time.perf_counter() - started,
        "comparison": "same snapshot/task/provenance; treatment adds existing 10/30 s summary",
        "scope": "Actual Jev attention path; isolated LLM evidence assessment, not full UI/planner/controller evaluation"})
    write_report(out)


def write_report(out):
    audit = json.loads((out / "summary_audit.json").read_text(encoding="utf-8"))
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    totals = audit["totals"]
    lines = ["# 26 段轨迹离线评估", "", "## 摘要事实核对", "",
        f"- {audit['clips']} 个候选片段，来自 {audit['source_sessions']} 个原始 session。",
        f"- 核对 {totals['windows']} 个重叠摘要窗口，失败 {totals.get('failed_windows', 0)} 个；起始未满窗口 {totals['warmup_windows']} 个。",
        "- 独立从 trajectory.csv 的保留位姿计算高度变化、累计航向、坡度/俯仰范围及均值；不调用 summarizer 的计算函数。",
        "- 派生地速/垂速不是仪表真值；没有空速、控制输入或故障标签。数值一致不等于能诊断飞行阶段或特情。", "",
        "## 信息保留与遗漏", "",
        f"完整 30 秒窗口共 {totals['full_30s_windows']} 个。以下计数是重叠窗口数，不是独立事件数：", "",
        f"- 高度净变化 <=10 ft，但窗口高度跨度 >=40 ft：{totals.get('altitude_return_with_excursion', 0)}。摘要保留跨度，未保留极值先后时刻。",
        f"- 同时出现左右各超过10度的坡度：{totals.get('opposite_banks_in_window', 0)}。范围保留，顺序不保留。",
        f"- 左右累计转向均 >=20度、净航向变化 <=10度：{totals.get('heading_reversal_hidden_by_net', 0)}。现有摘要缺少双向累计量，净变化可能掩盖往返。",
        f"- 文本四舍五入为0但仍带增减箭头：{totals.get('rounded_zero_with_direction', 0)}。细微变化的文字表达可能造成误读。",
        f"- 摘要采样间隔 median/p95/max：{audit['cadence_s']['median']:.3f}/{audit['cadence_s']['p95']:.3f}/{audit['cadence_s']['max']:.3f} 秒；这不是端到端发现延迟。", "",
        "## 模型案例与判分", "",
        "16 个有意挑选的诊断案例，覆盖9个原始session，包含同轨迹不同任务的对照。任务是测试条件，不冒充学员真实意图。",
        "输入保留原摘要内容；不会给模型参考答案或从原轨迹额外计算的事实。",
        "Jev 使用现有 assess_attention 判断 quiet/reason；LLM 使用隔离的结构化事实/任务评估提示，不执行控制。",
        "数值容差1 ft/deg；未知空速必须null，发动机故障应unknown。没有历史输入时不强迫模型猜测历史数值。",
        "主指标为任务判断、事实一致、历史恢复、未知保持；不能由此推导闭环操控成功率。", "",
        "| Case | Source clip / elapsed seconds | Condition | Expected attention |",
        "|---|---|---|---|"]
    for c in cases:
        lines.append(f"| {c['id']} | {c['clip_id']} / {c['source_time_s']:.1f} | {c['kind']} | {c['expected']['attention']} |")
    path = out / "model_results.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        aggregate = []
        lines += ["", "## API 对照结果", "", "| Model | Input | Valid / planned | Attention label match / valid | Latency median / p95 (ms) |",
                  "|---|---|---|---|---|"]
        for backend in ("jev", "llm"):
            for variant in ("latest_only", "with_summary"):
                group = [r for r in rows if r["backend"] == backend and r["variant"] == variant]
                valid = [r for r in group if "checks" in r]
                keys = set().union(*(r["checks"].keys() for r in valid))
                entry = {"backend": backend, "variant": variant, "planned": len(group), "valid": len(valid),
                    "passed": {k: sum(r["checks"].get(k, False) for r in valid) for k in sorted(keys)},
                    "errors": dict(Counter(r["error"] for r in group if "error" in r))}
                times = [r["latency_ms"] for r in valid]
                entry["latency_median_ms"] = statistics.median(times) if times else None
                entry["latency_p95_ms"] = float(np.percentile(times, 95)) if times else None
                if backend == "jev":
                    confidence = [r["response"]["answers"]["attention"].get("confidence") for r in valid]
                    confidence = [v for v in confidence if v is not None]
                    entry["confidence_min"] = min(confidence, default=None)
                    entry["confidence_median"] = statistics.median(confidence) if confidence else None
                aggregate.append(entry)
                delay = f"{entry['latency_median_ms']:.0f} / {entry['latency_p95_ms']:.0f}" if times else "NA"
                lines.append(f"| {backend} | {variant} | {len(valid)} / {len(group)} | {entry['passed'].get('attention', 0)} / {len(valid)} | {delay} |")
        save(out / "model_aggregate.json", aggregate)
        lines += ["", "一次小样本诊断，不是独立测试集上的性能估计。案例包含重复观测对照，置信度不作为正确性标签。",
                  "传输失败与判断错误分开统计；API时延不包含在线调度/执行反馈。完整回答与逐字段分数见 model_results.jsonl。"]
        lines += ["", "### 历史信息利用", ""]
        for entry in aggregate:
            if entry["backend"] == "llm":
                recovered = sum(v for k, v in entry["passed"].items() if k.endswith("_recovered"))
                lines.append(f"- {entry['variant']}：准确恢复历史数值 {recovered}/{entry['valid'] * 3} 项（高度净变化、累计航向、高度跨度）。")
        lines += ["- 不提供历史时返回null是正确的缺失处理，不应把历史恢复为0解释为模型胡答或能力差。",
                  "- 提供摘要后的历史数值已显式包含在输入中；这验证了信息传递/读取，不是复杂飞行推理或控制能力。"]
        lines += ["", "### 逐案例文字答复", ""]
        for case in cases:
            lines += [f"#### {case['id']}：{case['kind']}", "", f"测试任务：{case['task']}", ""]
            for row in rows:
                if row["case_id"] == case["id"] and row["backend"] == "llm" and "response" in row:
                    lines.append(f"- {row['variant']}：{row['response'].get('reply', '')}")
            lines.append("")
    else:
        lines += ["", "API 尚未运行；不能从摘要核对推导模型判断正确率。"]
    notes_path = out / "review_notes.json"
    if notes_path.exists():
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        lines += ["", "## 结果解释与文字核对", "", f"核对方式：{notes['method']}", ""]
        lines += ["- " + text for text in notes["conclusions"]]
        for item in notes["findings"]:
            lines += ["", f"### {item['case_id']} / {item['variant']}", "", item["finding"], "", item["implication"]]
    lines += ["", "## 使用边界", "",
        "这批数据可用于摘要回放、状态事实问答和带显式任务的离线注意力评估。",
        "不提供故障分类、飞行阶段全标签、真实意图、控制效果或偏好训练的ground truth。",
        "后续用于模型调参时按原session/日期分组，不能随机拆分相邻窗口；本次案例是开发诊断集，不是最终测试集。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", action="store_true", help="Run bounded real APIs on the previously frozen cases")
    parser.add_argument("--report-only", action="store_true", help="Render existing results without data or API reruns")
    parser.add_argument("--budget-s", type=float, default=240)
    args = parser.parse_args()
    if not 0 < args.budget_s <= 300:
        parser.error("API budget must be between 0 and 300 seconds")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(args.output)
    elif args.models:
        run_models(args.output, args.budget_s)
    else:
        audit(args.library, args.output)


if __name__ == "__main__":
    main()
