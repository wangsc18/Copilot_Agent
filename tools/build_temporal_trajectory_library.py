"""Rebuild retained trajectories as temporal evidence and run a bounded API comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_core.temporal_state_summary import FIELD_SPECS, SCHEMA_VERSION, UNAVAILABLE, summarize_window
from tools.evaluate_trajectory_library import save, write_csv

PRIMARY_FIELDS = ("altitude_geometric_ft", "heading_unwrapped_deg", "roll_deg", "pitch_deg")
SCORE_TIME_TOLERANCE_S = 1.0
MIN_WINDOW_S = 29.5
PATTERNS = {
    "increase_then_decrease": "One substantial increase followed by a decrease; small noise ignored.",
    "decrease_then_increase": "One substantial decrease followed by an increase; small noise ignored.",
    "increasing": "Increasing without a substantial opposite excursion.",
    "decreasing": "Decreasing without a substantial opposite excursion.",
    "stable": "Entire range is within the specified small-change tolerance.",
    "unknown": "The supplied evidence does not determine the order, or shows a more complex path.",
}
TIME_BINS = {
    "first_third": "Primary reversal occurs 0 <= offset < 10 seconds after the 30s window start.",
    "middle_third": "Primary reversal occurs 10 <= offset < 20 seconds after window start.",
    "last_third": "Primary reversal occurs at offset >= 20 seconds after window start.",
    "none": "No substantial primary reversal in the window.",
    "unknown": "The supplied evidence does not locate the primary reversal.",
}
ORDERS = {
    "altitude_first": "Geometric altitude maximum precedes the maximum signed roll by more than 1s.",
    "roll_first": "Maximum signed roll precedes geometric altitude maximum by more than 1s.",
    "together": "The two maxima occur within 1s of each other.",
    "not_applicable": "Altitude range <=10ft or signed roll range <=5deg; ordering nearly constant signals is not requested.",
    "unknown": "Both signals vary sufficiently but their maximum times/order are not supplied or determined.",
}
INSTRUCTIONS = (
    "Read the numerical evidence, not a flight-phase label. Describe the primary signal's substantial "
    "temporal pattern ignoring changes within its tolerance. 'Increase'/'decrease' refer to signed signal values, "
    "not to whether flying is good or bad. Unwrapped heading increases for right turns. "
    "A min/max RANGE or net change alone does NOT establish temporal order or reversal time. "
    "A 10s summary and a 30s summary may constrain but need not determine the whole 30s path. "
    "Choose unknown rather than guess. Timestamps are session acquisition elapsed seconds. "
    "Choose the turning extremum's observed timestamp, not the end of the window or the time a decision is confirmed. "
    "For maxima ordering use signed roll maximum, NOT maximum absolute bank. Use the first occurrence if tied. "
    "Missing airspeed is unknown, never infer IAS from ground speed. No diagnosis or simulator control."
)


def reference_pattern(t, y, tolerance):
    """Raw extrema plus drawdown checks, independent of the summary's polyline algorithm."""
    low, high = int(np.argmin(y)), int(np.argmax(y))
    span = float(np.ptp(y))
    if span <= tolerance:
        return "stable", None
    max_drawdown = lambda x: float(np.max(np.maximum.accumulate(x) - x))
    max_bounce = lambda x: float(np.max(x - np.minimum.accumulate(x)))
    for index, pattern in ((high, "increase_then_decrease"), (low, "decrease_then_increase")):
        offset = t[index] - t[0]
        if not 3 < offset < t[-1] - t[0] - 3:
            continue
        # Avoid boundary bins where a subsecond difference changes the categorical answer.
        if min(abs(offset - 10), abs(offset - 20)) < 1:
            continue
        if pattern == "increase_then_decrease":
            adequate = min(y[index] - y[0], y[index] - y[-1]) > 3 * tolerance
            simple = max_drawdown(y[:index + 1]) <= tolerance and max_bounce(y[index:]) <= tolerance
        else:
            adequate = min(y[0] - y[index], y[-1] - y[index]) > 3 * tolerance
            simple = max_bounce(y[:index + 1]) <= tolerance and max_drawdown(y[index:]) <= tolerance
        if adequate and simple:
            return pattern, float(t[index])
    if y[-1] - y[0] > 3 * tolerance and max_drawdown(y) <= tolerance:
        return "increasing", None
    if y[0] - y[-1] > 3 * tolerance and max_bounce(y) <= tolerance:
        return "decreasing", None
    return "unknown", None


def raw_order(t, altitude, roll):
    if np.ptp(altitude) <= 10 or np.ptp(roll) <= 5:
        return "not_applicable"
    difference = float(t[np.argmax(altitude)] - t[np.argmax(roll)])
    return "together" if abs(difference) <= 1 else "altitude_first" if difference < 0 else "roll_first"


def load_clip(path):
    with path.open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    def column(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in records])
    heading = column("heading_deg")
    # The production transformation uses modular differences; reference cases use np.unwrap separately.
    continuous = np.r_[heading[0], heading[0] + np.cumsum((np.diff(heading) + 180) % 360 - 180)]
    signals = {"altitude_geometric_ft": column("elevation_m") / 0.3048,
               "heading_unwrapped_deg": continuous, "pitch_deg": column("pitch_deg"), "roll_deg": column("roll_deg"),
               "ground_speed_est_kts": column("ground_speed_kts_est"),
               "vertical_speed_est_fpm": column("vertical_speed_fpm_est")}
    return records, column("t_s"), signals, heading


def check_window(window, t, signals):
    failed, max_errors = [], {}
    if window["n_samples"] != len(t) or window["end_s"] != float(t[-1]):
        failed.append("coverage")
    for name, y in signals.items():
        result = window["signals"][name]
        if not np.isfinite(y).all():
            if "segments" in result:
                failed.append(name + ":trend_across_missing")
            continue
        for key, expected in (("current", y[-1]), ("start", y[0]), ("min", np.min(y)),
                              ("max", np.max(y)), ("delta", y[-1] - y[0]),
                              ("min_at_s", t[np.argmin(y)]), ("max_at_s", t[np.argmax(y)])):
            if abs(result[key] - float(expected)) > 1e-6:
                failed.append(name + ":" + key)
        segments = result["segments"]
        if not segments:
            continue
        knots = [segments[0]["start_s"]] + [s["end_s"] for s in segments]
        values = [segments[0]["start"]] + [s["end"] for s in segments]
        error = float(np.max(np.abs(np.interp(t, knots, values) - y)))
        max_errors[name] = error
        if error > FIELD_SPECS[name]["tolerance"] + 1e-6:
            failed.append(name + ":reconstruction")
        if any(s["end_s"] > window["end_s"] or s["start_s"] < window["start_s"] for s in segments):
            failed.append(name + ":outside_window")
    return failed, max_errors


def build(library, out):
    catalog = list(csv.DictReader((library / "catalog.csv").open(encoding="utf-8-sig")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "windows").mkdir(exist_ok=True)
    (out / "cases").mkdir(exist_ok=True)
    manifest = {"schema_version": SCHEMA_VERSION, "source_library": str(library.resolve()),
        "clock": "source_session_acquisition_elapsed_seconds", "field_catalog": FIELD_SPECS,
        "unavailable": UNAVAILABLE, "window_sizes_s": [10, 30],
        "temporal_semantics": "Polyline and extrema are reconstructed from samples up to as_of_s. "
            "Event timestamps are historical observations, not real-time detection/confirmation timestamps. "
            "Segments approximate values within per-channel tolerance, not instructor-labelled phases. "
            "No interpolated data crosses a clip boundary or a missing-value gap.",
        "heading": "Window heading is unwrapped starting at its first compass reading; current true heading is modulo 360.",
        "position": "Latitude/longitude retained as current position; movement represented by heading and derived ground speed.",
        "discrete_events": "Unavailable modules carry quality/reason; empty discrete_events means no validated discrete source, not no real events."}
    save(out / "manifest.json", manifest)
    index, cases, check_errors = [], [], []
    overall_max = {}
    started = time.perf_counter()
    for clip in catalog:
        target = out / "windows" / (clip["clip_id"] + ".jsonl")
        if target.exists():
            raise FileExistsError(f"Preserve existing output: {target}")
        records, t, signals, heading = load_clip(library / clip["trajectory_file"])
        best, count, failures, segment_count = None, 0, 0, 0
        with (library / clip["summary_file"]).open(encoding="utf-8") as old, target.open("w", encoding="utf-8") as output:
            for line in old:
                previous = json.loads(line)
                end = int(np.searchsorted(t, previous["t_s"], side="right"))
                last = records[end - 1]
                frame = {"schema_version": SCHEMA_VERSION, "as_of_s": float(t[end - 1]),
                    "clock": "source_session_acquisition_elapsed_seconds", "clip_id": clip["clip_id"],
                    "source_seq": int(last["seq"]), "field_catalog": "../manifest.json",
                    "position": {"latitude_deg": float(last["latitude_deg"]), "longitude_deg": float(last["longitude_deg"])},
                    "heading_true_deg": float(heading[end - 1]),
                    "unavailable_groups": list(UNAVAILABLE), "discrete_events": [], "windows": {}}
                for size in (10, 30):
                    begin = int(np.searchsorted(t, frame["as_of_s"] - size, side="left"))
                    wt = t[begin:end]
                    values = {k: v[begin:end] for k, v in signals.items()}
                    # Reset unwrapped offset to this window's starting compass reading.
                    values["heading_unwrapped_deg"] = values["heading_unwrapped_deg"] - signals["heading_unwrapped_deg"][begin] + heading[begin]
                    window = summarize_window(wt, values, size)
                    frame["windows"][str(size)] = window
                    errors, maximum = check_window(window, wt, values)
                    count += 1
                    failures += bool(errors)
                    if errors and len(check_errors) < 10:
                        check_errors.append({"clip_id": clip["clip_id"], "as_of_s": frame["as_of_s"], "errors": errors})
                    for field, error in maximum.items():
                        overall_max[field] = max(overall_max.get(field, 0), error)
                    segment_count += sum(len(v.get("segments", [])) for v in window["signals"].values())
                    if size != 30 or window["coverage_s"] < MIN_WINDOW_S:
                        continue
                    reference_values = dict(values)
                    reference_values["heading_unwrapped_deg"] = np.degrees(np.unwrap(np.radians(heading[begin:end])))
                    for field in PRIMARY_FIELDS:
                        y, tolerance = reference_values[field], FIELD_SPECS[field]["tolerance"]
                        pattern, turn = reference_pattern(wt, y, tolerance)
                        if pattern == "unknown":
                            continue
                        reversal = turn is not None
                        # Prefer clear reversals near the middle; do not select using model responses.
                        score = (1000 if reversal else 0) + min(float(np.ptp(y)) / tolerance, 100)
                        if reversal:
                            score -= abs((turn - wt[0]) - 15)
                        if best is None or score > best[0]:
                            when = "none" if turn is None else "first_third" if turn - wt[0] < 10 else "middle_third" if turn - wt[0] < 20 else "last_third"
                            evidence = {"start_s": float(wt[0]), "end_s": float(wt[-1]),
                                "primary_min": float(y.min()), "primary_max": float(y.max()),
                                "primary_min_at_s": float(wt[np.argmin(y)]), "primary_max_at_s": float(wt[np.argmax(y)]),
                                "altitude_max_at_s": float(wt[np.argmax(values["altitude_geometric_ft"])]),
                                "roll_max_at_s": float(wt[np.argmax(values["roll_deg"])])}
                            best = (score, {"clip_id": clip["clip_id"], "session_id": clip["session_id"],
                                "source_trajectory": clip["trajectory_file"], "primary_field": field,
                                "new_summary": frame, "old_summary": previous,
                                "expected": {"pattern": pattern, "turn_time_bin": when,
                                    "event_order": raw_order(wt, values["altitude_geometric_ft"], values["roll_deg"]),
                                    "ias": "unknown", "turn_at_s": turn}, "raw_reference": evidence}, begin, end)
                output.write(json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n")
        if best is None:
            raise ValueError(f"No unambiguous full-window case for {clip['clip_id']}")
        case = best[1]
        case["id"] = f"temporal-{len(cases) + 1:02d}"
        case["raw_window_file"] = "cases/" + case["id"] + ".csv"
        write_csv(out / case["raw_window_file"], records[best[2]:best[3]])
        cases.append(case)
        index.append({"clip_id": clip["clip_id"], "session_id": clip["session_id"], "windows": count,
            "failed_windows": failures, "piecewise_segments": segment_count,
            "windows_file": "windows/" + target.name, "model_case": case["id"],
            "case_pattern": case["expected"]["pattern"], "case_field": case["primary_field"]})
        print(json.dumps(index[-1]), flush=True)
    write_csv(out / "catalog.csv", index)
    save(out / "cases.json", cases)
    save(out / "build_result.json", {"clips": len(index), "windows": sum(r["windows"] for r in index),
        "failed_windows": sum(r["failed_windows"] for r in index), "max_reconstruction_error": overall_max,
        "failures": check_errors, "model_cases": len(cases), "patterns": dict(Counter(c["expected"]["pattern"] for c in cases)),
        "elapsed_s": time.perf_counter() - started})
    save(out / "example_window.json", {**cases[0]["new_summary"], "field_catalog": "manifest.json"})
    report(out)


def context(case, variant):
    old, new = case["old_summary"], case["new_summary"]
    selected = list(dict.fromkeys((case["primary_field"], "altitude_geometric_ft", "roll_deg")))
    result = {"primary_signal": case["primary_field"], "small_change_tolerance": FIELD_SPECS[case["primary_field"]]["tolerance"],
              "clock": "session acquisition elapsed seconds", "as_of_s": new["as_of_s"],
              "window_start_s": new["windows"]["30"]["start_s"], "field_catalog": {k: FIELD_SPECS[k] for k in selected},
              "unavailable": UNAVAILABLE}
    if variant == "temporal_v2":
        result["windows"] = {key: {**{k: value[k] for k in ("start_s", "end_s", "coverage_s")},
            "signals": {name: value["signals"][name] for name in selected}}
            for key, value in new["windows"].items()}
    else:
        # Existing production-style summary, including both time scales but no fabricated chronology.
        result["windows"] = {key: {k: value[k] for k in ("window_s", "trend", "window_metrics", "token", "jumps")}
                             for key, value in old["summaries"].items()}
        result["latest"] = {k: v for k, v in old["summaries"]["30"]["current"].items()
                            if k in ("altitude_ft", "pitch_deg", "roll_deg", "heading_true_deg", "airspeed_kts")}
        result["legacy_field_mapping"] = {"altitude_ft": "altitude_geometric_ft", "delta_heading_deg": "unwrapped cumulative change"}
    return result


def questions():
    return {name: {"type": "choice", "instructions": INSTRUCTIONS, "criteria": options}
            for name, options in (("pattern", PATTERNS), ("turn_time_bin", TIME_BINS), ("event_order", ORDERS),
                                  ("ias", {"known": "A valid IAS measurement is available.", "unknown": "IAS is unavailable."}))}


def run_models(out, budget_s):
    from external_agent_chat_ui import load_env_files
    from agent_core.jev_client import JevClient
    from openai import OpenAI

    load_env_files()
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    path = out / "model_results.jsonl"
    if path.exists():
        raise FileExistsError("Existing API results are preserved; use a new output directory")
    jev = JevClient()
    llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL") or None,
                 timeout=15, max_retries=0)
    model = os.getenv("OPENAI_MODEL") or "deepseek-v4-flash"
    prompt = INSTRUCTIONS + "\nReturn one JSON object with pattern, turn_time_bin, event_order, ias using these choices: " + json.dumps(
        {k: v["criteria"] for k, v in questions().items()}) + (
        "\nAlso return turn_at_s as the primary reversal timestamp, or null if unknown/no reversal; "
        "reply as one short Chinese sentence explaining the order and timestamp evidence. No lengthy analysis.")
    started, streak, disabled = time.perf_counter(), Counter(), set()
    with path.open("w", encoding="utf-8") as f:
        try:
            for i, case in enumerate(cases):
                # Alternate order to reduce a systematic cache/warmup timing advantage.
                variants = ("legacy", "temporal_v2") if i % 2 == 0 else ("temporal_v2", "legacy")
                for variant in variants:
                    payload = context(case, variant)
                    for backend in ("jev", "llm"):
                        if time.perf_counter() - started > budget_s:
                            disabled.update(("jev", "llm"))
                        row = {"case_id": case["id"], "variant": variant, "backend": backend,
                               "requested_model": jev.model if backend == "jev" else model}
                        tick = time.perf_counter()
                        if backend in disabled:
                            row["error"] = "skipped_after_time_budget_or_repeated_errors"
                        else:
                            try:
                                if backend == "jev":
                                    response = jev.ask(payload, questions())
                                    answer = {k: v["choice"] for k, v in response["answers"].items()}
                                    row.update(response=response, answer=answer, usage=response.get("usage"))
                                else:
                                    options = {"extra_body": {"thinking": {"type": "disabled"}}} if "deepseek" in model.lower() else {}
                                    response = llm.chat.completions.create(model=model, temperature=0, max_tokens=650,
                                        response_format={"type": "json_object"}, messages=[{"role": "system", "content": prompt},
                                            {"role": "user", "content": json.dumps(payload)}], **options)
                                    choice = response.choices[0]
                                    row.update(raw_content=choice.message.content, finish_reason=choice.finish_reason,
                                               usage=response.usage.model_dump() if response.usage else None)
                                    answer = json.loads(choice.message.content or "")
                                    row["answer"] = answer
                                row["checks"] = {key: answer.get(key) == case["expected"][key]
                                                 for key in ("pattern", "turn_time_bin", "event_order", "ias")}
                                if backend == "llm" and case["expected"]["turn_at_s"] is not None:
                                    value = answer.get("turn_at_s")
                                    row["turn_time_error_s"] = abs(value - case["expected"]["turn_at_s"]) if type(value) in (int, float) else None
                                    row["checks"]["turn_time_within_1s"] = row["turn_time_error_s"] is not None and row["turn_time_error_s"] <= SCORE_TIME_TOLERANCE_S
                                streak[backend] = 0
                            except Exception as exc:
                                row["error"] = type(exc).__name__
                                if isinstance(exc, RuntimeError) and str(exc).startswith("Jev HTTP "):
                                    row["error"] = str(exc)
                                streak[backend] += 1
                                if streak[backend] >= 2:
                                    disabled.add(backend)
                        row["latency_ms"] = round((time.perf_counter() - tick) * 1000, 1)
                        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        f.flush()
                        print(json.dumps({k: row[k] for k in ("case_id", "variant", "backend", "checks", "error") if k in row}), flush=True)
        finally:
            jev.close()
            llm.close()
    save(out / "model_config.json", {"llm_model": model, "jev_model": jev.model, "llm_prompt": prompt,
        "jev_questions": questions(), "budget_s": budget_s, "elapsed_s": time.perf_counter() - started,
        "scope": "Offline temporal evidence probes on both APIs; not live routing, attention or flight-control validation."})
    report(out)


def report(out):
    result = json.loads((out / "build_result.json").read_text(encoding="utf-8"))
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    lines = ["# 时序摘要 V2：26段轨迹重建与模型对照", "", "## 数据与格式", "",
        f"- 26段保留轨迹，共生成 {result['windows']} 个10/30秒窗口；字段数值、极值时刻、时间边界及分段重构检查失败 {result['failed_windows']} 个。",
        "- 当前值、起止值、净变化、极值与发生时刻、均值、变化速率及有序分段统一在JSON中。来源、单位、误差容差见manifest.json。",
        "- 可靠范围为位姿与派生地速/垂速；其余仪表/系统/操纵信息标为不可用，未用冻结读数补齐。",
        "- 每段windows文件只保存新摘要；不复制原始采集数据。catalog.csv列出26段对应文件。",
        "- 时刻使用原session采集时钟。历史极值定位不是实时检测时刻，派生速率也不等于经过验证的模拟时钟速率。",
        "- 分段是有界误差折线，描述参数如何变化，不是飞行阶段、故障或学员意图标签。",
        "", "## 数值重构", "", "| Field | Allowed error | Observed maximum error |", "|---|---:|---:|"]
    for name, maximum in result["max_reconstruction_error"].items():
        lines.append(f"| {name} | {FIELD_SPECS[name]['tolerance']} | {maximum:.6f} |")
    lines += ["", "## 案例与独立参考", "",
        "每个片段选择一个清晰的30秒窗口；优先往返变化，短小/低变化片段保留单调或稳定对照。不是随机抽样性能估计。",
        "参考从原轨迹CSV直接求极值时刻，并独立检查前后路径的单调性/容许噪声，不读取摘要分段作为答案。",
        "Jev通过固定选项回答变化顺序、转折时段、跨通道极值顺序；LLM另给转折秒数。时间容差1秒。",
        "跨通道问题比较几何高度最大值与最大有符号坡度的时刻，不把绝对值最大坡度混入。",
        "新旧格式使用相同窗口/问题；旧格式证据不足时unknown是合理弃答，不能等同于错误自信判断。",
        "本次是离线时序问答探针，不是现有在线提醒/路由/控制策略的端到端通过率。", "",
        "| Case | Clip | Primary signal | Raw-reference pattern | Turn timestamp (s) |", "|---|---|---|---|---|"]
    for case in cases:
        lines.append(f"| {case['id']} | {case['clip_id']} | {case['primary_field']} | {case['expected']['pattern']} | {case['expected']['turn_at_s']} |")
    path = out / "model_results.jsonl"
    if path.exists():
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        aggregates = []
        lines += ["", "## API结果", "", "| Model | Input | Parsed / planned | Pattern | Time bin | Cross-channel order | Median ms |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for backend in ("jev", "llm"):
            for variant in ("legacy", "temporal_v2"):
                group = [r for r in rows if r["backend"] == backend and r["variant"] == variant]
                valid = [r for r in group if "checks" in r]
                counts = {k: sum(r["checks"].get(k, False) for r in valid) for k in ("pattern", "turn_time_bin", "event_order", "ias", "turn_time_within_1s")}
                times = [r["latency_ms"] for r in valid]
                errors = [r["turn_time_error_s"] for r in valid if r.get("turn_time_error_s") is not None]
                timing_n = sum("turn_time_within_1s" in r["checks"] for r in valid)
                usage_in = [(r.get("usage") or {}).get("prompt_tokens", (r.get("usage") or {}).get("input_tokens", 0)) for r in valid]
                refs = {c["id"]: c["expected"] for c in cases}
                ordered = [r for r in valid if refs[r["case_id"]]["event_order"] != "not_applicable"]
                excluded = [r for r in valid if refs[r["case_id"]]["event_order"] == "not_applicable"]
                entry = {"backend": backend, "variant": variant, "planned": len(group), "valid": len(valid), "passed": counts,
                    "timing_cases": timing_n, "time_error_median_s_when_answered": statistics.median(errors) if errors else None,
                    "latency_median_ms": statistics.median(times) if times else None,
                    "latency_p95_ms": float(np.percentile(times, 95)) if times else None,
                    "input_tokens_median": statistics.median(usage_in) if usage_in else None,
                    "cross_order_applicable_correct": sum(r["checks"]["event_order"] for r in ordered),
                    "cross_order_applicable_cases": len(ordered),
                    "cross_order_not_applicable_correct": sum(r["checks"]["event_order"] for r in excluded),
                    "cross_order_not_applicable_cases": len(excluded),
                    "wrong_non_unknown": {k: sum(not r["checks"][k] and r["answer"].get(k) != "unknown" for r in valid)
                                          for k in ("pattern", "turn_time_bin", "event_order")},
                    "unknown_answers": {k: sum(r["answer"].get(k) == "unknown" for r in valid) for k in ("pattern", "turn_time_bin", "event_order")},
                    "errors": dict(Counter(r["error"] for r in group if "error" in r))}
                aggregates.append(entry)
                lines.append(f"| {backend} | {variant} | {len(valid)}/{len(group)} | {counts['pattern']} | {counts['turn_time_bin']} | {counts['event_order']} | {entry['latency_median_ms']} |")
        save(out / "model_aggregate.json", aggregates)
        lines += ["", "### 时刻与跨通道顺序", ""]
        for a in aggregates:
            lines.append(f"- {a['backend']} / {a['variant']}：真正涉及跨通道时刻比较的案例正确 {a['cross_order_applicable_correct']}/{a['cross_order_applicable_cases']}；"
                         f"低变化、不适合比较的案例识别正确 {a['cross_order_not_applicable_correct']}/{a['cross_order_not_applicable_cases']}。")
            if a["timing_cases"]:
                lines.append(f"- LLM {a['variant']}：转折时刻误差<=1秒 {a['passed']['turn_time_within_1s']}/{a['timing_cases']}，拒答计入分母，JSON解析失败另列。")
        lines += ["", "### 输入成本与格式", ""]
        for a in aggregates:
            lines.append(f"- {a['backend']} / {a['variant']}：输入token中位数 {a['input_tokens_median']}，p95时延 {a['latency_p95_ms']} ms。")
        lines += ["- Parsed只表示返回可解析并已评分，不等于全部JSON字段约束满足。",
                  "- 正确率表是对原始轨迹事实的恢复数量。unknown弃答与明确错误分别列于model_aggregate.json，不将信息缺失一概归因于模型能力。",
                  "不对同一批案例调参重测；完整API回答见model_results.jsonl，输入和参考见cases.json。", "", "## 逐案例答复", ""]
        for case in cases:
            lines += [f"### {case['id']}", "", f"参考：{json.dumps(case['expected'], ensure_ascii=False)}", ""]
            for row in rows:
                if row["case_id"] == case["id"]:
                    lines.append(f"- {row['backend']} / {row['variant']}：{json.dumps(row.get('answer', row.get('error')), ensure_ascii=False)}")
            lines.append("")
    notes_path = out / "review_notes.json"
    if notes_path.exists():
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        lines += ["", "## 结果解释", "", notes["method"], ""]
        lines += ["- " + item for item in notes["conclusions"]]
        for item in notes["findings"]:
            lines += ["", f"### {item['case_id']}", "", item["finding"]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--budget-s", type=float, default=240)
    args = parser.parse_args()
    if not 0 < args.budget_s <= 300:
        parser.error("API budget must be within (0, 300] seconds")
    if args.models:
        run_models(args.output, args.budget_s)
    elif args.report_only:
        report(args.output)
    else:
        build(args.library, args.output)


if __name__ == "__main__":
    main()
