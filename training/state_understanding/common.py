"""Portable data contract, completion masking, and factual QA scoring."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import statistics

from protocol import (CONTRACT_VERSION, PROMPT_VERSION, FACT_SCHEMA, FIELD_UNITS, TASK_RULES,
                      conforms, normalize_facts, prose_check)
from joint_protocol import (EXTENSION_VERSION, OBSERVATION_VERSION, SCHEMAS as JOINT_SCHEMAS,
                            messages as joint_messages, numeric_tolerance as joint_tolerance)
from partner_protocol import (VERSION as PARTNER_VERSION, SCHEMAS as PARTNER_SCHEMAS,
                              PROMPT_VERSION as PARTNER_PROMPT_VERSION,
                              messages as partner_messages, score as partner_score,
                              forecast_metrics, validate_observation)
from reasoning_protocol import (VERSION as REASONING_VERSION, SCHEMAS as REASONING_SCHEMAS,
                                messages as reasoning_messages, score as reasoning_score,
                                validate_context as validate_reasoning)

CONTRACTS = {**FACT_SCHEMA, **JOINT_SCHEMAS, **PARTNER_SCHEMAS, **REASONING_SCHEMAS}
TOLERANCES = {"altitude_ft": 5.0, "airspeed_kts": 1.0, "ground_speed_kts": 1.0,
              "vertical_speed_fpm": 50.0, "pitch_deg": 0.5, "roll_deg": 0.5,
              "heading_magnetic_deg": 1.0, "throttle_cmd": 0.01}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataset_metadata(directory):
    manifest = json.loads((Path(directory) / "manifest.json").read_text("utf-8"))
    result = {key: manifest.get(key) for key in ("dataset_version", "task_extension", "task_extensions",
                                                "observation_version", "partner_prompt_version")}
    if PARTNER_VERSION in manifest.get("task_extensions", []):
        result["partner_prompt_version"] = PARTNER_PROMPT_VERSION
    if REASONING_VERSION in manifest.get("task_extensions", []):
        result["reasoning_version"] = REASONING_VERSION
    return result


def evaluation_pairs(rows, meta, split, tasks=None, input_condition=None):
    pairs = [(row, m) for row, m in zip(rows[split], meta[split]) if not tasks or m["task"] in tasks]
    if not pairs:
        raise ValueError("No examples match the selected evaluation tasks")
    if input_condition == "state_only" and any(m["task"] != "partner_forecast" for _, m in pairs):
        raise ValueError("Use --tasks partner_forecast for the state-only ablation")
    return pairs


def load_data(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise ValueError(f"Use the {CONTRACT_VERSION} dataset with this runner; old labels cannot be silently rescored")
    rows = {s: read_jsonl(directory / (s + ".jsonl")) for s in ("train", "validation", "test")}
    provenance = read_jsonl(directory / "provenance.jsonl")
    meta = {s: [None] * len(items) for s, items in rows.items()}
    sessions, dates, ids = {}, {}, set()
    for item in provenance:
        split, index = item["split"], item["split_row"]
        if item["id"] in ids or split not in rows or not 0 <= index < len(rows[split]):
            raise ValueError("Duplicate ID or invalid provenance row")
        ids.add(item["id"])
        if meta[split][index] is not None:
            raise ValueError("Duplicate split_row")
        meta[split][index] = item
        for groups, key in ((sessions, "session_id"), (dates, "date_group")):
            if groups.setdefault(item[key], split) != split:
                raise ValueError(f"Cross-split leakage: {key}={item[key]}")
        if not item["input_start_s"] <= item["input_end_s"] <= item["as_of_s"]:
            raise ValueError("Non-causal provenance interval")
        row = rows[split][index]
        if [x["role"] for x in row["prompt"]] != ["system", "user"] or len(row["completion"]) != 1:
            raise ValueError("Expected system/user prompt and one completion")
        if row["completion"][0]["role"] != "assistant" or item["task"] not in CONTRACTS:
            raise ValueError("Invalid completion role or task")
        if json.loads(row["completion"][0]["content"]) != item["expected"]:
            raise ValueError("Completion disagrees with provenance")
        context = json.loads(row["prompt"][-1]["content"])
        if item["task"] in REASONING_SCHEMAS:
            if REASONING_VERSION not in manifest.get("task_extensions", []):
                raise ValueError("Reasoning tasks require an explicit extension")
            validate_reasoning(context, item)
            continue
        if item["task"] in PARTNER_SCHEMAS:
            if PARTNER_VERSION not in manifest.get("task_extensions", []):
                raise ValueError("Partner tasks require an explicit dataset extension")
            validate_observation(context, item)
            continue
        if context["temporal_evidence"]["end_timestamp_s"] > item["as_of_s"] + 1e-6:
            raise ValueError("Future evidence in prompt")
        if item["task"] in JOINT_SCHEMAS:
            if manifest.get("task_extension") != EXTENSION_VERSION or context.get("observation_version") != OBSERVATION_VERSION:
                raise ValueError("Joint tasks require the matching offline observation protocol")
            if abs(context["control_evidence"]["end_timestamp_s"] - context["temporal_evidence"]["end_timestamp_s"]) > 1e-6:
                raise ValueError("State/control observation cutoffs differ")
            if item.get("control_end_s") is not None and not item["input_start_s"] <= item["control_end_s"] <= item["as_of_s"]:
                raise ValueError("Non-causal control provenance")
    if any(not items or any(m is None for m in meta[s]) for s, items in rows.items()):
        raise ValueError("Empty split or missing provenance")
    if manifest["counts"] != {s: len(items) for s, items in rows.items()}:
        raise ValueError("Manifest count mismatch")
    return rows, meta


def prompt_messages(row, task, input_condition=None):
    if task in REASONING_SCHEMAS:
        if input_condition == "state_only":
            raise ValueError("Reasoning requires state/control context")
        return reasoning_messages(row, task)
    if task in PARTNER_SCHEMAS:
        return partner_messages(row, task, input_condition)
    if input_condition == "state_only":
        raise ValueError("State-only ablation is defined for partner_forecast only")
    if task in JOINT_SCHEMAS:
        return joint_messages(row, task)
    messages = copy.deepcopy(row["prompt"])
    # A task-wide contract, never a schema inferred from an individual gold answer.
    messages[0]["content"] += (
        "\n任务协议 " + CONTRACT_VERSION + "：只返回一个JSON对象，顶层仅status、answer、facts。"
        "status只能为known或unknown；answer为简短中文，不输出推理过程。"
        "facts的键名是协议固定的英文单词，必须逐字使用下面给出的键名，不能换成输入的通道名，也不能添加通道名前缀。"
        "例如field是固定键名，altitude_ft只能作为field的字符串值，不能作为facts的键名。"
        "facts是扁平对象，下列各字段直接放在facts下面，不再以通道名嵌套，不添加额外字段。"
        "所有列出的字段均保留，不可用数值用null而不是0。可额外添加字符串reason说明缺失原因。"
        "下面是字段类型/枚举说明，不是答案值：" + json.dumps(FACT_SCHEMA[task], ensure_ascii=False) +
        "\n判定规则：" + TASK_RULES[task] +
        "\n若协议包含field，它的值为所问通道的标识；unit的值按下表使用：" + json.dumps(FIELD_UNITS) +
        "。例如读取高度的格式为{\"status\":\"known\",\"answer\":\"当前高度为1234英尺。\","
        "\"facts\":{\"field\":\"altitude_ft\",\"value\":1234,\"unit\":\"ft\"}}；"
        "这是虚构格式示例，不能复制示例数值，其他任务必须使用各自协议的键名。"
        "只回答当前问题，不能把其他窗口的值拼进来。"
        "trajectory_complete只表示是否保留完整变化过程；它为false不等于current、delta、min/max或极值时间无效。"
        "已知无效(false)与未知(null)不同。answer的数字、方向、先后必须与facts一致。"
    )
    return messages


def prompt_ids(tokenizer, row, task, input_condition=None):
    return tokenizer.apply_chat_template(prompt_messages(row, task, input_condition), tokenize=True,
                                         add_generation_prompt=True, enable_thinking=False)


def encode_example(tokenizer, row, task, max_length):
    prefix = prompt_ids(tokenizer, row, task)
    # Concatenate at the generation boundary, including Qwen's empty-thinking prefix.
    completion = tokenizer.encode(row["completion"][0]["content"], add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an end-of-turn EOS token")
    completion += [tokenizer.eos_token_id]
    ids = prefix + completion
    if len(ids) > max_length:
        raise ValueError(f"Example requires {len(ids)} tokens > {max_length}; no silent truncation")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prefix) + completion}


def score_response(raw, expected, task, truncated=False):
    if task in REASONING_SCHEMAS:
        return reasoning_score(raw, expected, task, truncated)
    if task in PARTNER_SCHEMAS:
        return partner_score(raw, expected, task, truncated)
    result = {"json_valid": False, "format_valid": False, "facts_correct": False,
              "correct": False, "status_correct": False, "prose_conflict": False,
              "prose_checked": False, "truncated": truncated,
              "errors": [], "format_errors": [], "numeric_errors": {}}
    try:
        actual = json.loads(raw)
    except (ValueError, TypeError):
        result["errors"] = ["invalid_json"]
        return result
    if not isinstance(actual, dict) or not isinstance(actual.get("status"), str) or actual["status"] not in {"known", "unknown"} or not isinstance(actual.get("facts"), dict) or not isinstance(actual.get("answer"), str) or not actual["answer"].strip():
        result["errors"] = ["invalid_schema"]
        return result
    result["json_valid"] = True
    original = actual["facts"]
    schema = CONTRACTS[task]
    for key, specification in schema.items():
        if key not in original or not conforms(original[key], specification):
            result["format_errors"].append("facts." + key)
    result["format_errors"] += ["extra_fact." + key for key in original if key not in schema and key != "reason"]
    result["format_errors"] += ["extra_top_level." + key for key in actual if key not in {"status", "answer", "facts"}]
    if "reason" in original and not isinstance(original["reason"], str):
        result["format_errors"].append("facts.reason")
    result["format_valid"] = not result["format_errors"] and not truncated
    result["status_correct"] = actual["status"] == expected["status"]
    if not result["status_correct"]:
        result["errors"].append("status")
    truth, facts = expected["facts"], normalize_facts(original)
    for key, value in truth.items():
        if key == "reason":
            continue
        found = facts.get(key)
        if isinstance(value, bool):
            good = type(found) is bool and found == value
        elif isinstance(value, (int, float)):
            good = type(found) in (int, float) and math.isfinite(found)
            if good:
                error = abs(found - value)
                if task == "current" and truth.get("field") == "heading_magnetic_deg" and key == "value":
                    error = abs((found - value + 180) % 360 - 180)
                tolerance = (1.0 if key.endswith("_at_s") else 0.05 if key == "lateral_deviation_dots"
                             else 0.001 if key == "target" else TOLERANCES.get(truth.get("field"), 5.0 if task == "target_gap" else 0.001))
                if task in JOINT_SCHEMAS:
                    tolerance = joint_tolerance(task, key, truth)
                result["numeric_errors"][key] = {"absolute_error": error, "tolerance": tolerance}
                good = error <= tolerance
        else:
            good = found == value
        if not good:
            result["errors"].append("facts." + key)
    # Additional fields affect format, not whether the requested factual slots match.
    result["facts_correct"] = not result["errors"] and not truncated
    result["prose_check"] = prose_check(actual["answer"], facts, task)
    result["prose_conflict"] = bool(result["prose_check"]["errors"])
    result["prose_checked"] = bool(result["prose_check"]["checked_rules"])
    result["errors"] += result["prose_check"]["errors"]
    result["correct"] = result["facts_correct"] and not result["prose_conflict"]
    return result


def summarize_predictions(predictions):
    def metrics(items):
        n = len(items)
        return {"n": n, **{key + "_rate": sum(p["score"][key] for p in items) / n
                           for key in ("correct", "facts_correct", "json_valid", "format_valid", "status_correct", "prose_conflict", "prose_checked", "truncated")}}
    if not predictions:
        raise ValueError("No predictions")
    grouped = defaultdict(list)
    errors = defaultdict(list)
    for p in predictions:
        for key, value in (("task", p["task"]), ("status", p["expected"]["status"]), ("session", p["session_id"])):
            grouped[(key, value)].append(p)
        for key, error in p["score"]["numeric_errors"].items():
            field = p["expected"]["facts"].get("field", p["task"])
            errors[f"{field}.{key}"].append(error["absolute_error"])
    by_group = {key: {} for key in ("task", "status", "session")}
    for (key, value), items in grouped.items():
        by_group[key][value] = metrics(items)
    latencies = sorted(p["latency_s"] for p in predictions)
    result = {"overall": metrics(predictions), "by_group": by_group,
            "task_macro_correct": statistics.mean(m["correct_rate"] for m in by_group["task"].values()),
            "session_macro_correct": statistics.mean(m["correct_rate"] for m in by_group["session"].values()),
            "numeric_errors_parseable_only": {k: {"n": len(v), "mae": statistics.mean(v)} for k, v in errors.items()},
            "generation_latency_s": {"p50": statistics.median(latencies), "p95": latencies[math.ceil(.95 * len(latencies)) - 1]},
            "response_tokens_mean": statistics.mean(p["generated_tokens"] for p in predictions),
            "prose_conflict_ids": [p["id"] for p in predictions if p["score"]["prose_conflict"]],
            "note": "Format and factual matching are separate. correct means facts match with no detected prose contradiction, NOT full prose correctness. Prose checks cover explicit phrases only; extra assertions and unchecked prose require manual review. Correlated windows are not independent trials."}
    if any(p["task"] in PARTNER_SCHEMAS for p in predictions):
        result["partner_scoring_note"] = "Partner tasks score structured facts only, not free-text meaning, intention, causality or flight quality."
    if any(p["task"] in REASONING_SCHEMAS for p in predictions):
        result["reasoning_scoring_note"] = "Weak-label semantic consistency and constructed-goal reasoning, not accuracy against recorded human intentions. Free-text explanation is not automatically validated."
    forecasts = forecast_metrics(predictions)
    if forecasts:
        result["forecasts_by_horizon_field"] = forecasts
    return result


def data_report(rows, meta):
    return {s: {"examples": len(items), "sessions": len({m["session_id"] for m in meta[s]}),
                "tasks": dict(Counter(m["task"] for m in meta[s])),
                "status": dict(Counter(m["expected"]["status"] for m in meta[s]))}
            for s, items in rows.items()}
