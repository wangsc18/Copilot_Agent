"""Experimental compact observations; hypotheses are not annotated intentions."""
from __future__ import annotations

import copy
import json

from partner_protocol import PROMPT_VERSION as BASE_PROMPT_VERSION, number, score


VERSION = "partner-compact-probe-v3"
STATE_ORDER = ["altitude_ft", "airspeed_kts", "pitch_deg", "roll_deg"]
ACTION_KEYS = ("status", "changed_controls", "command_activity", "unavailable_controls")
RESPONSE_KEYS = ("status", "changed_controls", "state_changes")
BRIEF_KEYS = ACTION_KEYS + ("state_changes", "possible_intent", "conditional_effect")
CHANGE_KEYS = ("control", "delta", "first_change_at_s")
COMMAND_KEYS = ("control", "observed_activity", "last_phase", "last_nonidle_at_s")
STATE_KEYS = ("available", "start", "current")


def input_contract(context):
    """Use causal observation metadata only; no reference answers or future samples."""
    evidence = context["control_evidence"]
    controls = {}
    for name, spec in evidence["fields"].items():
        signal = evidence.get("signals", {}).get(name, {})
        available = evidence.get("coverage_complete") is True and signal.get("quality") == "valid"
        event = None
        if spec["kind"] != "command_phase" and available and "first_change_at_s" in signal:
            event = signal["first_change_at_s"] is not None
        controls[name] = {"available": available, "change_event_exists": event}
    states = {}
    evidence = context["state_evidence"]
    for name in STATE_ORDER:
        signal = evidence.get("signals", {}).get(name, {})
        states[name] = {"available": name in evidence["fields"] and signal.get("quality") == "valid"
                        and number(signal.get("start")) and number(signal.get("current"))}
    return {"controls": controls, "states": states}


def evidence_sources(context):
    sources = {}
    for group, prefix in (("control_evidence", "control"), ("state_evidence", "state")):
        for name, signal in context[group].get("signals", {}).items():
            sources[prefix + ":" + name] = {k: signal[k] for k in (
                "quality", "start", "current", "delta", "first_change_at_s", "observed_activity", "last_phase")
                if k in signal}
    for name, value in context.get("current_auxiliary_readings", {}).items():
        sources["aux:" + name] = {"current": value}
    return sources


def _schema_object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _schema_names(names):
    result = {"type": "array", "items": {"type": "string"}}
    if names:
        result["items"]["enum"] = list(names)
    else:
        result["maxItems"] = 0
    return result


def response_schema(context, task):
    """Input event/validity guards; all observation numbers remain model outputs."""
    contract = input_contract(context)
    fields = context["control_evidence"]["fields"]
    axes = [n for n, s in fields.items() if s["kind"] != "command_phase"
            and contract["controls"][n]["change_event_exists"] is True]
    commands = [n for n, s in fields.items() if s["kind"] == "command_phase" and contract["controls"][n]["available"]]
    unavailable = [n for n in fields if not contract["controls"][n]["available"]]
    properties = {"status": {"type": "string", "enum": ["known", "unknown"]}}
    if task in {"partner_action", "partner_brief"}:
        changes = {"type": "array", "items": _schema_object({
            "control": {"type": "string", "enum": axes} if axes else {"type": "string"},
            "delta": {"type": "number"}, "first_change_at_s": {"type": "number"}})}
        if not axes:
            changes["maxItems"] = 0
        activity = {"type": "array", "items": _schema_object({
            "control": {"type": "string", "enum": commands} if commands else {"type": "string"},
            "observed_activity": {"type": "boolean"},
            "last_phase": {"type": "string", "enum": ["idle", "begin", "held", "end", "once"]},
            "last_nonidle_at_s": {"type": ["number", "null"]}})}
        if not commands:
            activity["maxItems"] = 0
        missing = _schema_names(unavailable)
        missing.update(minItems=len(unavailable), maxItems=len(unavailable))
        properties.update(changed_controls=changes, command_activity=activity, unavailable_controls=missing)
    else:
        properties["changed_controls"] = _schema_names(axes)
    if task in {"partner_response", "partner_brief"}:
        states = {}
        for name in STATE_ORDER:
            available = contract["states"][name]["available"]
            item = {"available": {"type": "boolean", "enum": [available]}}
            if available:
                item.update(start={"type": "number"}, current={"type": "number"})
            states[name] = _schema_object(item)
        properties["state_changes"] = _schema_object(states)
    if task == "partner_brief":
        references = _schema_names(evidence_sources(context))
        references["minItems"] = 1
        hypothesis = {"anyOf": [{"type": "null"}, _schema_object({
            "summary": {"type": "string"}, "evidence": references})]}
        properties.update(possible_intent=copy.deepcopy(hypothesis), conditional_effect=copy.deepcopy(hypothesis))
    return _schema_object(properties)


def messages(context, task):
    context = copy.deepcopy(context)
    contract = input_contract(context)
    context["input_contract"] = contract
    if task == "partner_brief":
        context["question"] = "理解伙伴过去的操纵及同期状态变化，简述可能的当前意图和当前操作延续时的可能影响。"
    fields = context["control_evidence"]["fields"]
    axes = [n for n, s in fields.items() if s["kind"] != "command_phase"
            and contract["controls"][n]["change_event_exists"] is True]
    commands = [n for n, s in fields.items() if s["kind"] == "command_phase" and contract["controls"][n]["available"]]
    keys = ACTION_KEYS if task == "partner_action" else RESPONSE_KEYS if task == "partner_response" else BRIEF_KEYS
    rules = (
        "只用截至t=0的state/control证据；不执行操纵，不猜测未来操作者会采取什么新动作。"
        "只输出一个JSON，不输出answer、facts或推理过程。协议为" + VERSION + "。"
        "顶层键严格为" + json.dumps(keys) + "。键必须齐全，列表可空，无重复成员。"
        "status为known或unknown，只描述观察事实的可用性，不表示推测确定。"
        "使用输入中的原始通道名和具名对象，不使用整数下标、位置数组或类型占位符。"
        "input_contract是程序从本题过去记录编译的事件/可用性说明，不是意图或未来预测。"
        "changed_controls覆盖change_event_exists=true的操纵轴/手柄；false表示无已记录的超阈值事件，null表示未知。"
        "false/null均不能改成发生在0秒的事件。真实first_change_at_s=0代表当前事件，仍应保留。"
        "即使delta很小或回到原值，只要事件标记为true仍要列入；不要只按delta筛选。"
        "每个操纵都独立检查，不因另一个通道变化更明显而漏掉它；delta和first_change_at_s读取同名统计量，"
        "不能把current、start或局部轨迹段的变化当成窗口delta。"
        "unavailable_controls严格列input_contract中available=false的操纵。"
        "trajectory_complete=false不否定有效统计量。程序补齐单位、时间窗并计算方向、状态差值。"
        "数值保留4位小数即可。已观察到变化事件的轴/手柄候选名：" + json.dumps(axes) + "。"
    )
    if task in {"partner_action", "partner_brief"}:
        rules += ("changed_controls的每项对象只有control、delta、first_change_at_s。"
                  "command_activity每项只有control、observed_activity、last_phase、last_nonidle_at_s，"
                  "只列kind=command_phase且全窗口有效的命令，含未活动者；阶段为idle/begin/held/end/once，"
                  "observed_activity为布尔，无最后活动时间则null。允许的命令名：" + json.dumps(commands) + "。")
        if not commands:
            rules += "本输入没有任何命令通道，command_activity必须是空列表[]，不能添加示例项。"
    else:
        rules += "changed_controls是操纵通道名字符串列表，不是对象列表。"
    if task != "partner_action":
        rules += ("state_changes改为按状态名索引的对象，必须覆盖全部四个键："
                  + json.dumps(STATE_ORDER) + "。每个状态先复制input_contract中available布尔值。"
                  "available=true时对象只有available、start、current，数值从同名统计量读取；"
                  "available=false时对象只有available:false，禁止输出start/current，更不能补0或复制其他通道。"
                  "不再输出单独的unavailable_states；程序由每个状态的available生成它。"
                  "不能用几何高度、航向或其他字段替代。")
    if task == "partner_brief":
        rules += (
            "先准确观察，再解释，不能把同期相关当作唯一因果。"
            "possible_intent、conditional_effect均为null或只有summary、evidence的对象。"
            "summary用一句短中文，evidence为下列真实输入引用的非空列表："
            + json.dumps(list(evidence_sources(context))) + "。引用存在不等于解释已被证实。"
            "意图是可能解释；状态下降不等于想下降，也不能无依据称正在爬升；"
            "不能把任意横滚调整解释成爬升或改平。无任务/对话证据时，不编造目标、侧风等未提供条件。"
            "条件性影响只讨论当前已观察操纵和环境大致延续时的定性影响，说明假设，"
            "不给精确未来数值，不能预言下一次操作。"
            "输入轴正负与拉杆/压杆的对应关系不清楚时，不武断地把正数等同于抬头。"
            "只有证据充分时才给具体推测，否则使用null；没有意图标注，不必填满两个解释。"
        )
    return [{"role": "system", "content": rules},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))}]


def compact_target(expected, context, task):
    """Encode only existing observation labels; no synthetic intent/effect labels."""
    facts = expected["facts"]
    if task == "partner_action":
        return {"status": expected["status"],
                "changed_controls": [{k: v[k] for k in CHANGE_KEYS} for v in facts["changed_controls"]],
                "command_activity": copy.deepcopy(facts["command_activity"]),
                "unavailable_controls": list(facts["unavailable_controls"])}
    states = {name: {"available": False} for name in STATE_ORDER}
    for item in facts["state_changes"]:
        states[item["field"]] = {"available": True, "start": item["start"], "current": item["current"]}
    return {"status": expected["status"], "changed_controls": list(facts["changed_controls"]), "state_changes": states}


def _object(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("Wrong compact keys")


def _names(values, allowed):
    if not isinstance(values, list) or any(not isinstance(v, str) or v not in allowed for v in values):
        raise ValueError("Expected names from the input metadata")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate names")
    return list(values)


def _rows(values, keys, identity, names):
    if not isinstance(values, list):
        raise ValueError("Expected a list of named objects")
    for value in values:
        _object(value, keys)
    _names([v[identity] for v in values], names)
    return values


def _numeric(*values):
    if not all(number(v) for v in values):
        raise ValueError("Expected finite numbers, not expressions or booleans")


def _direction(delta, tolerance):
    return "increase" if delta > tolerance else "decrease" if delta < -tolerance else "small_net_change"


def decode(value, context, task):
    """Recover metadata/arithmetic, never replace model-provided numbers with labels."""
    _object(value, ACTION_KEYS if task == "partner_action" else RESPONSE_KEYS if task == "partner_response" else BRIEF_KEYS)
    if value["status"] not in {"known", "unknown"}:
        raise ValueError("Invalid compact status")
    contract = input_contract(context)
    fields = context["control_evidence"]["fields"]
    axes = [n for n, s in fields.items() if s["kind"] != "command_phase"
            and contract["controls"][n]["change_event_exists"] is True]
    command_names = [n for n, s in fields.items() if s["kind"] == "command_phase" and contract["controls"][n]["available"]]
    action = None
    response = None
    if task in {"partner_action", "partner_brief"}:
        changes, commands = [], []
        for item in _rows(value["changed_controls"], CHANGE_KEYS, "control", axes):
            _numeric(item["delta"], item["first_change_at_s"])
            changes.append({**item, "net_direction": _direction(item["delta"], fields[item["control"]]["tolerance"])})
        for item in _rows(value["command_activity"], COMMAND_KEYS, "control", command_names):
            if type(item["observed_activity"]) is not bool or item["last_phase"] not in {
                    "idle", "begin", "held", "end", "once"} or (item["last_nonidle_at_s"] is not None and not number(item["last_nonidle_at_s"])):
                raise ValueError("Invalid command-phase row")
            commands.append(dict(item))
        action = {"status": value["status"], "answer": "已按紧凑操作记录还原事实。", "facts": {
            "window_s": context["history_s"], "changed_controls": changes, "command_activity": commands,
            "unavailable_controls": _names(value["unavailable_controls"], [n for n in fields if not contract["controls"][n]["available"]])}}
    if task in {"partner_response", "partner_brief"}:
        states, unavailable = [], []
        _object(value["state_changes"], STATE_ORDER)
        for name in STATE_ORDER:
            item = value["state_changes"][name]
            available = contract["states"][name]["available"]
            _object(item, STATE_KEYS if available else ("available",))
            if type(item["available"]) is not bool or item["available"] != available:
                raise ValueError("State availability contradicts the input validity mask")
            if not available:
                unavailable.append(name)
                continue
            start, current = item["start"], item["current"]
            _numeric(start, current)
            spec = context["state_evidence"]["fields"][name]
            delta = round(current - start, 4)
            states.append({"field": name, "unit": spec["unit"], "start": start, "current": current,
                           "delta": delta, "net_direction": _direction(delta, spec["tolerance"])})
        changed = ([v["control"] for v in action["facts"]["changed_controls"]] if action is not None else
                   _names(value["changed_controls"], axes))
        response = {"status": value["status"], "answer": "已按紧凑同期状态记录还原事实。", "facts": {
            "window_s": context["history_s"], "changed_controls": changed, "state_changes": states,
            "unavailable_states": unavailable}}
    if task != "partner_brief":
        return action if task == "partner_action" else response
    sources = evidence_sources(context)
    hypotheses = {}
    for key, label, status in (("possible_intent", "intent", "hypothesis"),
                               ("conditional_effect", "effect", "conditional_hypothesis")):
        item = value[key]
        if item is None:
            hypotheses[label] = {"status": "not_inferred", "text": None, "evidence": []}
            continue
        _object(item, ("summary", "evidence"))
        if not isinstance(item["summary"], str) or not item["summary"].strip():
            raise ValueError("Hypothesis summary must be nonempty")
        references = _names(item["evidence"], sources)
        if not references:
            raise ValueError("Non-null hypothesis requires observation references")
        hypotheses[label] = {"status": status, "text": item["summary"],
                             "evidence": [{"reference": ref, "observed": sources[ref]} for ref in references]}
    return {"action": action, "response": response, "hypotheses": hypotheses}


def _primitive(value, task):
    result = copy.deepcopy(value)
    facts = result.get("facts", {})
    facts.pop("window_s", None)
    for item in facts.get("changed_controls", []):
        if isinstance(item, dict):
            item.pop("net_direction", None)
    if task == "partner_response":
        for item in facts.get("state_changes", []):
            if isinstance(item, dict):
                for key in ("delta", "net_direction", "unit"):
                    item.pop(key, None)
    return result


def evaluate_facts(actual, expected, task, truncated=False):
    raw = json.dumps(actual, ensure_ascii=False, allow_nan=False)
    factual = score(raw, expected, task, truncated)
    primitive = score(json.dumps(_primitive(actual, task), ensure_ascii=False),
                      _primitive(expected, task), task, truncated)
    return {"factual_score": factual, "primitive_facts_correct": primitive["facts_correct"]}
