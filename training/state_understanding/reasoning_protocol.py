"""Evidence-grounded behavior tasks; constructed goals are not recorded intentions."""
from __future__ import annotations

import copy
import json

if __package__:
    from .partner_protocol import format_errors, number, validate_observation
else:  # Standalone server bundle.
    from partner_protocol import format_errors, number, validate_observation


VERSION = "partner-reasoning-v1"
DIRECTION = "increase|decrease|small_change|unknown"
BANK_EVOLUTION = "toward_level|away_from_level|opposite_bank_sides|small_change|unknown"
SCHEMAS = {
    "situation_understanding": {
        "altitude_trend": DIRECTION,
        "bank_side": "left_bank|right_bank|near_level|unknown",
        "bank_evolution": BANK_EVOLUTION,
        "airspeed_trend": DIRECTION,
        "pitch_trend": DIRECTION,
    },
    "behavior_understanding": {
        "roll_activity": "recorded_change|no_recorded_change|unknown",
        "bank_response": BANK_EVOLUTION,
        "power_activity": "increase|decrease|changed_with_small_net|no_recorded_change|unknown",
        "joint_observation": "power_reduction_during_descent|power_increase_during_climb|other_or_no_pairing|unknown",
    },
    "goal_alignment": {
        "current_relation": "above|below|within_tolerance|unknown",
        "required_change": "increase|decrease|maintain|unknown",
        "progress": "distance_reduced|distance_increased|crossed_target|small_change|unknown",
        "gap": "number|null",
    },
    "intent_understanding": {
        "assessment_scope": "constructed_goal|behavior_hypothesis",
        "hypothesis_support": "explicit_goal_supports|explicit_goal_conflicts|trajectory_consistent_only|trajectory_inconsistent|not_identifiable",
        "observed_match": "consistent|inconsistent|no_clear_trend|unknown",
    },
}
QUESTIONS = {
    "situation_understanding": "概括过去窗口的高度、空速和俯仰趋势，以及当前坡度方向和坡度绝对值的变化。",
    "behavior_understanding": "解释可观察到的横滚操纵活动与坡度响应，以及动力调整与升降态势的组合；不要声称因果或真实意图。",
    "goal_alignment": "仅在给定的构造目标下，判断当前位置、仍需的变化方向，以及过去窗口是否接近或越过目标。",
    "intent_understanding": "评价候选意图：明确目标是否支持它？轨迹是否与它一致？没有明确目标时不得把行为解释确认为真实意图。",
}
RULES = {
    "situation_understanding": (
        "每个趋势使用对应有效signal.delta，与fields中的tolerance比较：大于T为increase，小于-T为decrease，其余small_change；无效为unknown。"
        "坡度为X-Plane有符号roll_deg：负为左、正为右；abs(current)<=T为near_level。"
        "坡度变化先检查首尾是否分处正负且两端绝对值都>T，是则opposite_bank_sides；"
        "否则比较abs(current)-abs(start)，<-T为toward_level，>T为away_from_level，其余small_change。"
        "这是窗口首尾态势，不宣称全过程单调，也不把near_level当作飞机高度保持不变。"
    ),
    "behavior_understanding": (
        "roll_activity只读取roll_input：全窗可用且first_change_at_s非null为recorded_change，null为no_recorded_change；不可用为unknown。"
        "bank_response独立按situation_understanding的坡度首尾规则判断，不能根据横滚输入正负猜坡度响应。"
        "power_activity只读取throttle_1：不可用为unknown，无事件为no_recorded_change；有事件时delta>T为increase，delta<-T为decrease，其余changed_with_small_net。"
        "joint_observation在动力或高度趋势未知时为unknown；动力decrease且高度decrease为power_reduction_during_descent；"
        "动力increase且高度increase为power_increase_during_climb；其余other_or_no_pairing。"
        "这些名称表示同期观察，不表示学员一定想爬升/下降，不证明动力变化导致升降。"
    ),
    "goal_alignment": (
        "scenario_goal是人为给定的假想目标，不是本段真实学员目标。"
        "field=absolute_roll_deg时取roll_deg的abs(start)、abs(current)；其他field用同名值。"
        "gap=target-current，保留4位小数；数值无效时gap=null且三个枚举均unknown。"
        "current-target>T为above且required_change=decrease；<-T为below且required_change=increase；其余within_tolerance且maintain。"
        "progress先判断start和current是否在目标两侧且两端距离都>T，是则crossed_target；"
        "否则比较abs(current-target)-abs(start-target)：<-T为distance_reduced，>T为distance_increased，其余small_change。"
        "越过目标不等于已经稳定保持；不能把gap的正负当作progress。"
    ),
    "intent_understanding": (
        "candidate_intent是假说，direction为increase/decrease/maintain。"
        "observed_match只描述轨迹：候选field为absolute_roll_deg时用绝对值首尾差，其他字段用有效signal.delta，与T判断increase/decrease/small_change，"
        "small_change对maintain为consistent，对其他方向为no_clear_trend；明显变化与候选方向一致为consistent，否则inconsistent；无效为unknown。"
        "有scenario_goal时assessment_scope=constructed_goal；用目标相对当前值需要的increase/decrease/maintain与候选方向比较，"
        "相同则explicit_goal_supports，不同则explicit_goal_conflicts；目标状态缺失则not_identifiable。"
        "即使目标支持，实际轨迹仍可能inconsistent，两者必须独立。"
        "无目标时assessment_scope=behavior_hypothesis；observed_match=consistent只能给trajectory_consistent_only，"
        "inconsistent给trajectory_inconsistent，其余not_identifiable。轨迹一致不是已知心理意图，也不是概率置信度。"
    ),
}


def observed_context(source):
    """Project a causal observation to the same evidence in training and live requests."""
    context = {key: copy.deepcopy(source[key]) for key in (
        "observation_version", "input_condition", "time_basis", "history_s", "state_evidence",
        "control_evidence", "current_auxiliary_readings", "interpretation") if key in source}
    allowed = {"quality", "start", "current", "delta", "first_change_at_s", "min", "max",
               "min_at_s", "max_at_s", "trajectory_complete", "segments", "transitions",
               "phase_runs", "observed_activity", "last_phase", "last_nonidle_at_s"}
    for name in ("state_evidence", "control_evidence"):
        group = context[name]
        group["signals"] = {field: {key: value for key, value in signal.items() if key in allowed}
                            for field, signal in group["signals"].items()}
        group["fields"] = {field: {key: value for key, value in spec.items() if key in (
            "unit", "tolerance", "kind", "value_role")}
            for field, spec in group["fields"].items()}
    context["reasoning_version"] = VERSION
    return context


def signal(context, field):
    source = "roll_deg" if field == "absolute_roll_deg" else field
    group = context["state_evidence"]
    value = group["signals"].get(source, {})
    if (value.get("quality") != "valid" or source not in group["fields"]
            or not all(number(value.get(k)) for k in ("start", "current"))):
        return None
    start, current = value["start"], value["current"]
    if field == "absolute_roll_deg":
        start, current = abs(start), abs(current)
    return start, current, group["fields"][source]["tolerance"]


def trend(context, field):
    values = signal(context, field)
    if values is None:
        return "unknown"
    start, current, tolerance = values
    if field == "absolute_roll_deg":
        delta = current - start
    else:
        delta = context["state_evidence"]["signals"][field].get("delta", current - start)
    return "increase" if delta > tolerance else "decrease" if delta < -tolerance else "small_change"


def bank_evolution(context):
    values = signal(context, "roll_deg")
    if values is None:
        return "unknown"
    start, current, tolerance = values
    if start * current < 0 and min(abs(start), abs(current)) > tolerance:
        return "opposite_bank_sides"
    delta = abs(current) - abs(start)
    return "toward_level" if delta < -tolerance else "away_from_level" if delta > tolerance else "small_change"


def activity(context, control):
    group = context["control_evidence"]
    value = group["signals"].get(control, {})
    if (group.get("coverage_complete") is not True or value.get("quality") != "valid"
            or control not in group["fields"] or "first_change_at_s" not in value):
        return "unknown"
    if value["first_change_at_s"] is None:
        return "no_recorded_change"
    if control == "roll_input":
        return "recorded_change"
    if not number(value.get("delta")):
        return "unknown"
    delta, tolerance = value["delta"], group["fields"][control]["tolerance"]
    return "increase" if delta > tolerance else "decrease" if delta < -tolerance else "changed_with_small_net"


def goal_facts(context):
    goal = context["scenario_goal"]
    values = signal(context, goal["field"])
    if values is None:
        return {"current_relation": "unknown", "required_change": "unknown", "progress": "unknown", "gap": None}
    start, current, tolerance = values
    target = goal["target"]
    gap = target - current
    relation, required = ("below", "increase") if gap > tolerance else (
        ("above", "decrease") if gap < -tolerance else ("within_tolerance", "maintain"))
    if (start - target) * (current - target) < 0 and min(abs(start - target), abs(current - target)) > tolerance:
        progress = "crossed_target"
    else:
        change = abs(current - target) - abs(start - target)
        progress = "distance_reduced" if change < -tolerance else "distance_increased" if change > tolerance else "small_change"
    return {"current_relation": relation, "required_change": required, "progress": progress, "gap": round(gap, 4)}


def short_answer(context, task, facts):
    directions = {"increase": "增加", "decrease": "减小", "small_change": "净变化较小", "unknown": "不可判定"}
    banks = {"toward_level": "坡度绝对值减小", "away_from_level": "坡度绝对值增大",
             "opposite_bank_sides": "首尾位于相反坡度侧", "small_change": "首尾坡度幅度接近", "unknown": "坡度响应不可判定"}
    if task == "situation_understanding":
        sides = {"left_bank": "左坡度", "right_bank": "右坡度", "near_level": "接近机翼水平", "unknown": "坡度方向未知"}
        return f"高度{directions[facts['altitude_trend']]}、空速{directions[facts['airspeed_trend']]}；当前{sides[facts['bank_side']]}，{banks[facts['bank_evolution']]}。"
    if task == "behavior_understanding":
        roll = {"recorded_change": "有横滚操纵变化记录", "no_recorded_change": "无超阈值横滚操纵变化记录", "unknown": "横滚操纵记录不可判定"}
        power = {"increase": "油门净增加", "decrease": "油门净减小", "changed_with_small_net": "油门发生变化但净变化小",
                 "no_recorded_change": "无超阈值油门变化记录", "unknown": "油门变化不可判定"}
        return f"{roll[facts['roll_activity']]}，同期{banks[facts['bank_response']]}；{power[facts['power_activity']]}。"
    if task == "goal_alignment":
        if facts["gap"] is None:
            return "目标明确，但对应状态数据不可用，无法判断进展。"
        required = {"increase": "还需增加", "decrease": "还需减小", "maintain": "已在目标容差内", "unknown": "方向不可判定"}
        progress = {"distance_reduced": "窗口内与目标距离缩小", "distance_increased": "窗口内与目标距离增大",
                    "crossed_target": "窗口首尾越过目标", "small_change": "窗口首尾目标距离接近", "unknown": "进展不可判定"}
        return f"按构造目标，{required[facts['required_change']]}；{progress[facts['progress']]}，不代表已稳定保持。"
    support = {"explicit_goal_supports": "给定构造目标支持该意图", "explicit_goal_conflicts": "给定构造目标与该意图冲突",
               "trajectory_consistent_only": "仅轨迹与该意图一致", "trajectory_inconsistent": "轨迹与该意图不一致", "not_identifiable": "证据不足以确定该意图"}
    observed = {"consistent": "轨迹方向一致", "inconsistent": "轨迹方向相反", "no_clear_trend": "无明显方向进展", "unknown": "轨迹方向未知"}
    return f"{support[facts['hypothesis_support']]}，{observed[facts['observed_match']]}；不确认真实操作者意图。"


def label(context, task):
    if task == "situation_understanding":
        roll = signal(context, "roll_deg")
        side = "unknown" if roll is None else "near_level" if abs(roll[1]) <= roll[2] else "left_bank" if roll[1] < 0 else "right_bank"
        facts = {"altitude_trend": trend(context, "altitude_ft"), "bank_side": side,
                 "bank_evolution": bank_evolution(context), "airspeed_trend": trend(context, "airspeed_kts"),
                 "pitch_trend": trend(context, "pitch_deg")}
    elif task == "behavior_understanding":
        power, vertical = activity(context, "throttle_1"), trend(context, "altitude_ft")
        pairing = "unknown" if "unknown" in (power, vertical) else (
            "power_reduction_during_descent" if power == vertical == "decrease" else
            "power_increase_during_climb" if power == vertical == "increase" else "other_or_no_pairing")
        facts = {"roll_activity": activity(context, "roll_input"), "bank_response": bank_evolution(context),
                 "power_activity": power, "joint_observation": pairing}
    elif task == "goal_alignment":
        facts = goal_facts(context)
    else:
        candidate = context["candidate_intent"]
        observed = trend(context, candidate["field"])
        requested = candidate["direction"]
        match = "unknown" if observed == "unknown" else (
            "consistent" if observed == requested or observed == "small_change" and requested == "maintain" else
            "no_clear_trend" if observed == "small_change" else "inconsistent")
        goal = context.get("scenario_goal")
        if goal:
            required = goal_facts(context)["required_change"]
            support = "not_identifiable" if required == "unknown" else (
                "explicit_goal_supports" if required == requested else "explicit_goal_conflicts")
        else:
            support = {"consistent": "trajectory_consistent_only", "inconsistent": "trajectory_inconsistent"}.get(match, "not_identifiable")
        facts = {"assessment_scope": "constructed_goal" if goal else "behavior_hypothesis",
                 "hypothesis_support": support, "observed_match": match}
    status = "unknown" if all(v is None or v == "unknown" for v in facts.values()) else "known"
    return {"status": status, "answer": short_answer(context, task, facts), "facts": facts}


def messages(row, task):
    context = json.loads(row["prompt"][-1]["content"])
    rules = RULES["situation_understanding"] + RULES[task] if task == "behavior_understanding" else RULES[task]
    system = (
        "你是飞行协作中的态势与行为理解模块。只读取截至当前时刻的证据，不执行控制。协议：" + VERSION + "。"
        "本任务采用公开定义的弱监督语义，不代表真实意图或教员评价。"
        "scenario_goal若存在，是明确给定的构造情境，不是从轨迹推断出来的真实任务。"
        "输出一个JSON对象，顶层只有status、answer、facts；answer仅一句简短中文，不输出分析过程。"
        "status表示事实可判定性：仅当facts所有值均为unknown或null才为unknown，否则known；不表示意图置信度。"
        "facts严格使用下列键和枚举，不增加字段。number/null表示数值/空值类型："
        + json.dumps(SCHEMAS[task], ensure_ascii=False) + "。" + rules
        + "状态信号只有quality=valid且start/current可用才参与判断；其他为unknown/null。"
        "操纵轴的正负不能直接解释为飞机姿态变化；不把同期相关写成单一因果。"
        "阈值来自输入fields.tolerance，边界等于阈值视为小变化。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))}]


def response_schema(task):
    properties = {}
    for name, spec in SCHEMAS[task].items():
        properties[name] = {"type": ["number", "null"]} if spec == "number|null" else {"type": "string", "enum": spec.split("|")}
    facts = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    return {"type": "object", "properties": {"status": {"type": "string", "enum": ["known", "unknown"]},
            "answer": {"type": "string"}, "facts": facts}, "required": ["status", "answer", "facts"], "additionalProperties": False}


def score(raw, expected, task, truncated=False):
    result = {k: False for k in ("json_valid", "format_valid", "facts_correct", "correct", "status_correct", "prose_conflict", "prose_checked")}
    result.update(truncated=truncated, errors=[], format_errors=[], numeric_errors={})
    try:
        actual = json.loads(raw)
    except ValueError:
        result["errors"].append("invalid_json")
        return result
    if not isinstance(actual, dict) or not isinstance(actual.get("facts"), dict):
        result["errors"].append("invalid_schema")
        return result
    result["json_valid"] = True
    result["format_errors"] = format_errors(actual["facts"], SCHEMAS[task])
    if (set(actual) != {"status", "answer", "facts"} or actual.get("status") not in ("known", "unknown")
            or not isinstance(actual.get("answer"), str) or not actual["answer"].strip()):
        result["format_errors"].append("top_level")
    result["format_valid"] = not result["format_errors"] and not truncated
    result["status_correct"] = actual.get("status") == expected["status"]
    if not result["status_correct"]:
        result["errors"].append("status")
    for key, truth in expected["facts"].items():
        value = actual["facts"].get(key)
        if number(truth):
            valid = number(value) and abs(value - truth) <= .001
            if number(value):
                result["numeric_errors"][key] = {"absolute_error": abs(value - truth), "tolerance": .001}
        else:
            valid = key in actual["facts"] and value == truth
        if not valid:
            result["errors"].append("facts." + key)
    result["facts_correct"] = not result["errors"] and not truncated
    result["correct"] = result["facts_correct"] and result["format_valid"]
    return result


def validate_context(context, provenance):
    if context.get("reasoning_version") != VERSION:
        raise ValueError("Wrong reasoning version")
    observed = copy.deepcopy(context)
    for key in ("reasoning_version", "scenario_goal", "candidate_intent"):
        observed.pop(key, None)
    validate_observation(observed, provenance)
    goal = context.get("scenario_goal")
    candidate = context.get("candidate_intent")
    for value in (goal, candidate):
        if value and value.get("field") not in ("altitude_ft", "airspeed_kts", "absolute_roll_deg"):
            raise ValueError("Unsupported reasoning field")
    if goal and (goal.get("source") != "constructed_not_recorded" or not number(goal.get("target"))):
        raise ValueError("Constructed goal must be explicit and finite")
    if candidate and (candidate.get("direction") not in ("increase", "decrease", "maintain")
                      or goal and candidate["field"] != goal["field"]):
        raise ValueError("Invalid intent candidate")
    if provenance["task"] == "goal_alignment" and not goal:
        raise ValueError("Goal alignment requires an explicit scenario goal")
    if provenance["task"] == "intent_understanding" and not candidate:
        raise ValueError("Intent assessment requires a candidate")
