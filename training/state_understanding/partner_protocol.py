"""Offline partner observations and short-horizon forecasts for the same QA model."""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math

VERSION = "partner-understanding-v1"
PROMPT_VERSION = "partner-understanding-v1-isolated-tasks-v4"
DIRECTION = "increase|decrease|small_net_change"
STATE_TOLERANCES = {"altitude_ft": 5.0, "airspeed_kts": 1.0, "pitch_deg": 0.5, "roll_deg": 1.0}
SCHEMAS = {
    "partner_action": {
        "window_s": "number",
        "changed_controls": [{"control": "string", "delta": "number", "net_direction": DIRECTION,
                              "first_change_at_s": "number"}],
        "command_activity": [{"control": "string", "observed_activity": "boolean",
                              "last_phase": "idle|begin|held|end|once", "last_nonidle_at_s": "number|null"}],
        "unavailable_controls": ["string"],
    },
    "partner_response": {
        "window_s": "number", "changed_controls": ["string"],
        "state_changes": [{"field": "string", "unit": "string", "start": "number", "current": "number",
                           "delta": "number", "net_direction": DIRECTION}],
        "unavailable_states": ["string"],
    },
    "partner_forecast": {
        "horizon_s": "number",
        "states": [{"field": "string", "unit": "string", "value": "number", "delta": "number",
                    "net_direction": DIRECTION}],
    },
}
RULES = {
    "partner_action": (
        "changed_controls中的control只能是control_evidence.fields中kind不等于command_phase的键。"
        "对这些操纵通道，coverage_complete=true且signals[name].quality=valid时，"
        "用signals[name].first_change_at_s判定是否曾有超阈值操作：非null就列入，null则不列入。"
        "delta和first_change_at_s直接读取同名统计量，后者为相对当前的非正秒数。"
        "是否发生过操作与净变化方向是两件事：即使末值回到初值或abs(delta)<=tolerance，"
        "只要first_change_at_s非null仍必须列入，方向此时为small_net_change。"
        "first_change_at_s=0也属于非null，必须保留。不能仅因为delta非零就判定发生过超阈值操作。"
        "trajectory_complete=false只表示过程被压缩，不否定quality=valid的现成统计量。"
        "command_activity只能列出control_evidence.fields中kind严格等于command_phase且全窗口可用的通道，"
        "包括未活动的此类命令；不存在此类通道时必须为[]。last_phase等信息只从相应命令记录读取，"
        "不能把操纵轴保持某数值解释为命令held，也不能给continuous或latched通道生成命令阶段。"
        "unavailable_controls只能包含control_evidence.fields中的键，且仅列操纵记录无法完整观察的通道。"
        "state_evidence中某个仪表状态缺失，不能因此将它写入unavailable_controls。"
    ),
    "partner_response": (
        "changed_controls只能从control_evidence.fields中kind不等于command_phase的操纵通道选择，"
        "coverage_complete=true且signals[name].quality=valid、first_change_at_s非null时列入，"
        "不要用净变化很小来排除曾经变化过的通道，不能列入飞机状态名。"
        "只做这个选择，不以当前值非零、delta非零或通道名字的含义替代first_change_at_s判据。"
        "虚构选择示例：axis_A的delta=0.01且first_change_at_s=null，不列入；"
        "axis_B的delta=0但first_change_at_s=-4，要列入，因此该例changed_controls=[\"axis_B\"]。"
        "本题通道名和数值必须从本题输入读取，不能复制示例。"
        "state_changes则只从state_evidence.signals读取altitude_ft、airspeed_kts、pitch_deg、roll_deg，"
        "对quality=valid的状态直接读取start、current、delta，单位和容差读取state_evidence.fields。"
        "这四个状态中不可用或缺失的列入unavailable_states；trajectory_complete=false不否定有效统计量。"
        "state_changes和unavailable_states中不能放入操纵通道。只描述同期变化，不能声称操作是唯一原因。"
    ),
    "partner_forecast": (
        "只完成本题的未来状态预测，horizon_s使用forecast_horizon_s，states严格覆盖requested_fields。"
        "t=0是当前时刻，预测时长以采集秒数计。综合历史的近端变化、整体趋势、当前变化率及操纵线索，"
        "给出短期点估计；注意稳定、加速减速或趋势转折，不要一律复制当前值，也不要给稳定状态强加变化。"
        "可先用最近有效轨迹段的(末值-初值)/(末时刻-初时刻)估计每采集秒变化率，"
        "以当前值+变化率*预测秒数作为参考，再结合趋势转折与其他仪表修正，不强制所有状态线性延续。"
        "对高度可用垂直速度作单位交叉检查：ft/min除以60才是ft/s；若仿真倍速可见则考虑它。"
        "指示高度altitude_ft不能用几何高度elevation_m或AGL替代，指示空速也不能用地速替代。"
        "没有任务目标证据就不要假设飞机会在某个高度自动改平、回正或改变操纵。"
        "这里估计的不是控制指令，不能为了所谓保守或安全而任意缩小数据支持的变化幅度。"
        "未来操纵未知，不能声称伙伴会保持、停止或执行某个未来动作；这不妨碍根据现有证据作估计。"
        "逐通道先确定预计末值value，再计算delta=value-state_evidence.signals[field].current，"
        "最后用自己预测的delta和该状态容差计算net_direction。不要把过去10秒的delta当成未来delta。"
        "value和delta均保留4位小数，避免舍入造成自相矛盾；小数精度不代表预测置信度。"
        "预测参考终点为请求时间之前最近的实测状态，最多提前0.25秒。"
        "status=known表示该问题有可测量的参考结果，不表示预测具有确定性。"
    ),
}
TASK_SYSTEMS = {
    "partner_action": "你负责从历史操纵记录中准确提取操作事实，不执行操纵，不推断操作者、意图或操作好坏。",
    "partner_response": "你负责联合描述过去操纵与飞机状态的同期变化，不把观察到的相关性当作单一因果结论。",
    "partner_forecast": "你负责根据当前及过去的飞行状态和操纵线索估计未来1至5秒的飞机状态。未来状态未提供，输出是估计而非已知事实。",
}


def messages(row, task, input_condition=None):
    result = copy.deepcopy(row["prompt"])
    context = json.loads(result[-1]["content"])
    if input_condition == "state_only":
        if task != "partner_forecast":
            raise ValueError("State-only ablation is defined for partner_forecast only")
        context.pop("control_evidence", None)
        context["input_condition"] = "state_only"
        result[-1]["content"] = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    fields = context.get("control_evidence", {}).get("fields", {})
    control_names = [name for name, spec in fields.items() if spec["kind"] != "command_phase"]
    command_names = [name for name, spec in fields.items() if spec["kind"] == "command_phase"]
    if task == "partner_action":
        allowed = {"changed_controls": control_names, "command_activity": command_names,
                   "unavailable_controls": list(fields)}
    elif task == "partner_response":
        allowed = {"changed_controls": control_names, "state_changes": list(STATE_TOLERANCES),
                   "unavailable_states": list(STATE_TOLERANCES)}
    else:
        allowed = {"states": context["requested_fields"]}
    result[0]["content"] = (
        TASK_SYSTEMS[task] + "输入证据均截至当前时刻，不使用未来记录。"
        "\n输出协议 " + PROMPT_VERSION + "：仅输出status、answer、facts。status为known或unknown；"
        "answer用简短中文，facts使用以下固定结构。结构中的number、string等是类型而非答案，"
        "竖线表示枚举选项。所有键必须保留，不增加字段；列表允许为空，成员不可重复，排列顺序不限。"
        + json.dumps(SCHEMAS[task], ensure_ascii=False) + "\n" + RULES[task]
        + "\n方向的唯一计算规则：delta>tolerance为increase；delta<-tolerance为decrease；"
        "-tolerance<=delta<=tolerance为small_net_change，不能只看正负号。"
        "例如delta=+0.02且tolerance=0.05时是small_net_change，不是increase；"
        "当前值1000、预计值1002时delta=2，若tolerance=5则仍是small_net_change。例子是虚构的，不是本题答案。"
        "\n本题输出列表允许的通道名仅由输入元数据确定，不表示发生过变化或必须输出："
        + json.dumps(allowed, ensure_ascii=False) + "。"
    )
    if task != "partner_forecast":
        result[0]["content"] += (
            "\n来源边界：state_evidence描述飞机状态，control_evidence描述操纵输入。"
            "pitch_deg、roll_deg、高度、航向、垂直速度等不能写入control列表。"
            "操纵的方向容差只用control_evidence.fields[name].tolerance；"
            "状态的方向容差只用state_evidence.fields[field].tolerance，不能混用。"
            "本题操纵容差：" + json.dumps({n:s["tolerance"] for n,s in fields.items() if "tolerance" in s}, ensure_ascii=False)
        )
        if task == "partner_action" and not command_names:
            result[0]["content"] += "。此输入没有任何command_phase通道，command_activity必须为[]。"
    if task != "partner_action":
        result[0]["content"] += "\n状态方向容差：" + json.dumps(STATE_TOLERANCES)
    result[0]["content"] += (
        "\nanswer仅一句简短中文，与facts一致，不展开推理或添加其他任务。"
        "不可用的状态不能在answer中描述为稳定或有任何变化。没有超阈值操纵时不能为丰富描述而添加操作。"
    )
    return result


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def format_errors(value, schema, path="facts"):
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            return [path]
        return ([path + "." + k for k in value if k not in schema]
                + [path + "." + k for k in schema if k not in value]
                + [error for k, spec in schema.items()
                   if k in value for error in format_errors(value[k], spec, path + "." + k)])
    if isinstance(schema, list):
        if not isinstance(value, list):
            return [path]
        errors = [error for i, item in enumerate(value)
                  for error in format_errors(item, schema[0], f"{path}[{i}]")]
        identifiers = [v.get("control", v.get("field")) if isinstance(v, dict) else v for v in value]
        if any(identifiers.count(key) > 1 for key in identifiers):
            errors.append(path + ".duplicate")
        return errors
    valid = ((schema == "number" and number(value)) or
             (schema == "number|null" and (value is None or number(value))) or
             (schema == "string" and isinstance(value, str) and bool(value)) or
             (schema == "boolean" and type(value) is bool) or
             ("|" in schema and schema != "number|null" and isinstance(value, str) and value in schema.split("|")))
    return [] if valid else [path]


def score(raw, expected, task, truncated=False):
    result = {"json_valid": False, "format_valid": False, "facts_correct": False, "correct": False,
              "status_correct": False, "prose_conflict": False, "prose_checked": False,
              "truncated": truncated, "errors": [], "format_errors": [], "numeric_errors": {},
              "prose_check": {"checked_rules": [], "errors": []}}
    try:
        actual = json.loads(raw)
    except (ValueError, TypeError):
        result["errors"] = ["invalid_json"]
        return result
    if (not isinstance(actual, dict) or actual.get("status") not in ("known", "unknown")
            or not isinstance(actual.get("answer"), str) or not actual["answer"].strip()
            or not isinstance(actual.get("facts"), dict)):
        result["errors"] = ["invalid_schema"]
        return result
    result["json_valid"] = True
    result["format_errors"] = format_errors(actual["facts"], SCHEMAS[task])
    result["format_errors"] += ["extra_top_level." + k for k in actual if k not in {"status", "answer", "facts"}]
    result["format_valid"] = not result["format_errors"] and not truncated
    result["status_correct"] = actual["status"] == expected["status"]
    if not result["status_correct"]:
        result["errors"].append("status")

    def compare(found, truth, path="facts", owner=None):
        if isinstance(truth, dict):
            if not isinstance(found, dict):
                result["errors"].append(path)
                return
            for key, value in truth.items():
                compare(found.get(key), value, path + "." + key, truth)
        elif isinstance(truth, list):
            if not isinstance(found, list):
                result["errors"].append(path)
                return
            identity = ("control" if truth and isinstance(truth[0], dict) and "control" in truth[0]
                        else "field" if truth and isinstance(truth[0], dict) else None)
            if identity:
                indexed = {x[identity]: x for x in found if isinstance(x, dict) and isinstance(x.get(identity), str)}
                if len(indexed) != len(found) or set(indexed) != {x[identity] for x in truth}:
                    result["errors"].append(path + ".members")
                for value in truth:
                    compare(indexed.get(value[identity]), value, path + "." + value[identity], value)
            elif any(not isinstance(x, str) for x in found) or sorted(found) != sorted(truth):
                result["errors"].append(path)
        elif number(truth):
            key = path.rsplit(".", 1)[-1]
            tolerance = (0.1 if key.endswith("_at_s") else 1e-6 if key in {"window_s", "horizon_s"}
                         else STATE_TOLERANCES.get((owner or {}).get("field"), .005))
            if number(found):
                error = abs(found - truth)
                result["numeric_errors"][path] = {"absolute_error": error, "tolerance": tolerance}
                if error <= tolerance:
                    return
            result["errors"].append(path)
        elif type(found) is not type(truth) or found != truth:
            result["errors"].append(path)

    compare(actual["facts"], expected["facts"])
    result["facts_correct"] = not result["errors"] and not truncated
    result["correct"] = result["facts_correct"]
    if task == "partner_forecast":
        found = actual["facts"].get("states")
        result["forecast_errors"] = {}
        if isinstance(found, list) and not truncated:
            for truth in expected["facts"]["states"]:
                matches = [v for v in found if isinstance(v, dict) and v.get("field") == truth["field"]]
                if len(matches) != 1 or matches[0].get("unit") != truth["unit"]:
                    continue
                value = matches[0]
                if number(value.get("value")) and number(value.get("delta")):
                    result["forecast_errors"][truth["field"]] = {
                        "absolute_error": abs(value["value"] - truth["value"]),
                        "delta_absolute_error": abs(value["delta"] - truth["delta"]),
                        "direction_correct": value.get("net_direction") == truth["net_direction"],
                    }
    return result


def forecast_metrics(predictions):
    groups = defaultdict(list)
    for prediction in predictions:
        if prediction["task"] != "partner_forecast":
            continue
        facts = prediction["expected"]["facts"]
        for state in facts["states"]:
            value = prediction["score"].get("forecast_errors", {}).get(state["field"])
            for scope in ("all", "dynamic") if state["net_direction"] != "small_net_change" else ("all",):
                groups[(facts["horizon_s"], state["field"], state["unit"], scope)].append(value)
    result = {}
    for (horizon, field, unit, scope), values in sorted(groups.items()):
        valid = [v for v in values if v is not None]
        n, k = len(values), len(valid)
        result[f"{horizon:g}s.{field}.{scope}"] = {
            "n": n, "parsed": k, "unit": unit, "prediction_coverage": k / n,
            "mae_parseable_only": sum(v["absolute_error"] for v in valid) / k if k else None,
            "rmse_parseable_only": math.sqrt(sum(v["absolute_error"] ** 2 for v in valid) / k) if k else None,
            "delta_mae_parseable_only": sum(v["delta_absolute_error"] for v in valid) / k if k else None,
            "direction_accuracy_all": sum(v["direction_correct"] for v in valid) / n,
            "within_tolerance_rate_all": sum(v["absolute_error"] <= STATE_TOLERANCES[field] for v in valid) / n,
        }
    return result


def validate_observation(context, provenance):
    if context.get("observation_version") != VERSION or context.get("input_condition") != "state_control":
        raise ValueError("Partner tasks require the matching state/control observation protocol")
    allowed = {"question", "observation_version", "input_condition", "time_basis", "history_s", "state_evidence",
               "control_evidence", "current_auxiliary_readings", "interpretation", "requested_fields", "forecast_horizon_s"}
    if set(context) - allowed:
        raise ValueError("Unexpected partner input fields")
    if context["control_evidence"]["end_timestamp_s"] != 0:
        raise ValueError("Partner observations use a relative cutoff of zero")
    start = -context["history_s"] - .5

    def time_value(value):
        if value is not None and (not number(value) or not start <= value <= 1e-6):
            raise ValueError("Partner prompt contains out-of-window evidence")

    controls = context["control_evidence"]
    for key in ("first_sample_at_s", "last_sample_at_s"):
        time_value(controls.get(key))
    for evidence in (context["state_evidence"], controls):
        for signal in evidence["signals"].values():
            for key, value in signal.items():
                if key.endswith("_at_s"):
                    time_value(value)
            for key, columns in (("segments", 2), ("transitions", 1), ("phase_runs", 2)):
                for segment in signal.get(key, []):
                    for value in segment[:columns]:
                        time_value(value)
    if provenance.get("control_end_s") is not None and provenance["control_end_s"] > provenance["as_of_s"]:
        raise ValueError("Future control provenance")
    if provenance["task"] == "partner_forecast":
        horizon = context["forecast_horizon_s"]
        actual = provenance["label_end_s"] - provenance["label_start_s"]
        if (horizon not in (1, 3, 5) or abs(provenance["label_start_s"] - provenance["as_of_s"]) > 1e-6
                or not 0 < actual <= horizon + 1e-6 or horizon - actual > .250001):
            raise ValueError("Invalid forecast reference interval")
        if (len(set(context["requested_fields"])) != len(context["requested_fields"])
                or set(context["requested_fields"]) != {s["field"] for s in provenance["expected"]["facts"]["states"]}
                or provenance["expected"]["facts"]["horizon_s"] != horizon):
            raise ValueError("Forecast request and reference fields differ")
