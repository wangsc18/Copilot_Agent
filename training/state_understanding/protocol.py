"""Versioned question semantics and deliberately limited prose checks."""
from __future__ import annotations

import math
import re

CONTRACT_VERSION = "state-qa-v2"
PROMPT_VERSION = "state-qa-v2-explicit-keys"
FIELD_UNITS = {"altitude_ft": "ft", "airspeed_kts": "kt", "ground_speed_kts": "kt",
               "vertical_speed_fpm": "ft/min", "pitch_deg": "deg", "roll_deg": "deg",
               "heading_magnetic_deg": "deg", "throttle_cmd": "ratio"}
FACT_SCHEMA = {
    "current": {"field": "string", "value": "number|null", "unit": "string"},
    "net_change": {"field": "string", "delta": "number|null", "unit": "string",
                   "net_direction": "increase|decrease|small_net_change|null"},
    "extrema": {"field": "string", "unit": "string", "min": "number|null", "max": "number|null",
                "min_at_s": "number|null", "max_at_s": "number|null"},
    "temporal_pattern": {"field": "string", "pattern": "increasing|decreasing|stable|increase_then_decrease|decrease_then_increase|complex|unknown"},
    "peak_order": {"order": "altitude_first|roll_first|together|not_applicable|unknown",
                   "altitude_max_at_s": "number|null", "roll_max_at_s": "number|null"},
    "target_gap": {"target": "number", "difference": "number|null",
                   "relation": "above|below|within_5ft|null", "unit": "string"},
    "navigation": {"receiver": "nav1|nav2", "signal_valid": "boolean|null", "lateral_deviation_dots": "number|null"},
}
TASK_RULES = {
    "current": "读取当前值 current；磁航向归一化到[0,360)。当前值为null时status=unknown，不用地速替代空速。",
    "net_change": "只使用30秒窗口。delta=末值-初值，可以直接使用已提供的delta。T=fields中该通道的tolerance。delta>T为increase；delta<-T为decrease；其余为small_net_change。轨迹未完整保留不妨碍使用有效delta。",
    "extrema": "只使用30秒窗口的min/max和min_at_s/max_at_s，不用10秒窗口。相同极值取第一次；时间为相对当前的负秒数。轨迹未完整保留不妨碍使用已有极值及时间。",
    "temporal_pattern": (
        "只判断30秒窗口，T=fields中该通道的tolerance。轨迹未完整保留或信号缺失时pattern=unknown、status=unknown。"
        "有完整轨迹时按以下顺序判断：总范围<=T为stable；末值-初值>T且任意先高后低的回撤<=T为increasing；"
        "初值-末值>T且任意先低后高的反弹<=T为decreasing；"
        "内部最高点比首尾各高出>T，且此前回撤<=T、此后反弹<=T，为increase_then_decrease；"
        "内部最低点比首尾各低出>T，且此前反弹<=T、此后回撤<=T，为decrease_then_increase；"
        "其余为complex。以上六种完整轨迹分类status均为known。没有额外倍数或时间分箱门槛。"
    ),
    "peak_order": (
        "只使用30秒窗口的指示高度与有符号坡度角，不取坡度绝对值。若任一信号缺失，status=unknown、order=unknown。"
        "若高度max-min<=10ft或坡度max-min<=2deg，status=known、order=not_applicable，两时间填null。"
        "否则比较两个max_at_s：相差<=1秒为together；较小的时间戳更早，例如-20秒早于-5秒。"
        "高度较早为altitude_first，坡度较早为roll_first。只需已有极值与时间，不要求trajectory_complete=true。"
    ),
    "target_gap": "目标取自用户问题；difference=当前指示高度-目标。difference>5ft为above；difference<-5ft为below；其余为within_5ft。当前高度缺失则status=unknown，difference/relation=null。回答中的高低方向必须与relation及差值符号一致。",
    "navigation": "读取所问NAV接收机的horizontal_signal_valid。true表示已知有效，false表示已知无效，两者status=known；null表示有效性未知，status=unknown。未知不等于无效。只有信号明确为true时才报告已有横向偏差，其他情况偏差为null。",
}


def temporal_pattern(values, tolerance):
    """Classify observable trends with one explicit amplitude tolerance."""
    y = [float(v) for v in values]
    if not y or not all(math.isfinite(v) for v in y):
        return "unknown"

    def drawdown(sequence):
        high, result = sequence[0], 0.0
        for value in sequence:
            high = max(high, value)
            result = max(result, high - value)
        return result

    def bounce(sequence):
        return drawdown([-v for v in sequence])

    if max(y) - min(y) <= tolerance:
        return "stable"
    if y[-1] - y[0] > tolerance and drawdown(y) <= tolerance:
        return "increasing"
    if y[0] - y[-1] > tolerance and bounce(y) <= tolerance:
        return "decreasing"
    high, low = y.index(max(y)), y.index(min(y))
    if 0 < high < len(y) - 1 and min(y[high] - y[0], y[high] - y[-1]) > tolerance:
        if drawdown(y[:high + 1]) <= tolerance and bounce(y[high:]) <= tolerance:
            return "increase_then_decrease"
    if 0 < low < len(y) - 1 and min(y[0] - y[low], y[-1] - y[low]) > tolerance:
        if bounce(y[:low + 1]) <= tolerance and drawdown(y[low:]) <= tolerance:
            return "decrease_then_increase"
    return "complex"


def complete_label(task, answer):
    facts = answer["facts"]
    complete = {key: facts.get(key) for key in FACT_SCHEMA[task]}
    if "unit" in complete and complete["unit"] is None:
        complete["unit"] = FIELD_UNITS.get(facts.get("field"))
    if task == "temporal_pattern" and complete["pattern"] is None:
        complete["pattern"] = "unknown"
    if "reason" in facts:
        complete["reason"] = facts["reason"]
    return {**answer, "facts": complete}


def conforms(value, specification):
    for option in specification.split("|"):
        if option == "null" and value is None:
            return True
        if option == "number" and type(value) in (int, float) and math.isfinite(value):
            return True
        if option == "boolean" and type(value) is bool:
            return True
        if option == "string" and isinstance(value, str) and bool(value):
            return True
        if option not in {"null", "number", "boolean", "string"} and value == option:
            return True
    return False


def normalize_facts(facts):
    """Accept one self-named channel container for facts, not format compliance."""
    if len(facts) == 1:
        key, value = next(iter(facts.items()))
        if key in FIELD_UNITS and isinstance(value, dict):
            return {"field": key, **value}
    return facts


def prose_check(answer, facts, task):
    """Flag explicit contradictions only; unflagged free text still needs review."""
    errors, checked = [], []
    # Do not turn negated, conditional or uncertain statements into positive claims.
    clauses = re.split(r"[，。；;！？!?]", answer)
    answer = "，".join(c for c in clauses if not re.search(r"无法|不能|不确定|未能|是否|未知|并非|不是|如果|假如|假设|若", c))
    if task == "target_gap":
        relation = facts.get("relation")
        if re.search(r"(?:比目标|高于目标|低于目标)", answer):
            checked.append("target_direction_phrase")
            high = bool(re.search(r"比目标(?:高度)?(?:更)?高|高于目标", answer))
            low = bool(re.search(r"比目标(?:高度)?(?:更)?低|低于目标", answer))
            if (high and relation == "below") or (low and relation == "above"):
                errors.append("answer.target_direction")
        match = re.search(r"(?:差值为|差为|相差|差多少为)\s*([+-]?\d+(?:\.\d+)?)", answer)
        value = facts.get("difference")
        if match and type(value) in (int, float):
            checked.append("target_difference_phrase")
            if abs(abs(float(match[1])) - abs(value)) > 5:
                errors.append("answer.target_difference")
    elif task == "peak_order":
        height_first = bool(re.search(r"高度峰值(?:更早|先发生)", answer))
        roll_first = bool(re.search(r"坡度(?:角)?峰值(?:更早|先发生)", answer))
        if height_first or roll_first:
            checked.append("peak_order_phrase")
            if (height_first and facts.get("order") == "roll_first") or (roll_first and facts.get("order") == "altitude_first"):
                errors.append("answer.peak_order")
    elif task == "navigation":
        if "信号有效" in answer or "信号无效" in answer:
            checked.append("navigation_validity_phrase")
            if ("信号有效" in answer and facts.get("signal_valid") is not True) or ("信号无效" in answer and facts.get("signal_valid") is not False):
                errors.append("answer.navigation_validity")
    return {"errors": errors, "checked_rules": checked,
            "scope": "explicit phrases only; not a full semantic correctness certificate"}
