"""Additive offline QA tasks; the original state-qa-v2 prompts stay unchanged."""
import copy
import json


EXTENSION_VERSION = "state-control-qa-v1"
OBSERVATION_VERSION = "state-control-observation-v1"
CHANGE = "increase|decrease|small_net_change|unknown"
SCHEMAS = {
    "control_change": {"control": "string", "start": "number|null", "current": "number|null",
                       "delta": "number|null", "net_direction": CHANGE, "unit": "ratio"},
    "control_timing": {"first_control": "string", "second_control": "string",
                       "first_change_at_s": "number|null", "second_change_at_s": "number|null",
                       "order": "first_control_first|second_control_first|together|not_applicable|unknown"},
    "control_command": {"control": "string", "observed_activity": "boolean|null",
                        "last_phase": "idle|begin|held|end|once|null", "last_nonidle_at_s": "number|null"},
    "control_state": {"control": "string", "state_field": "string", "control_delta": "number|null",
                      "state_delta": "number|null", "state_unit": "string",
                      "control_net_direction": CHANGE, "state_net_direction": CHANGE,
                      "control_change_at_s": "number|null", "state_change_at_s": "number|null",
                      "order": "control_first|state_first|together|not_applicable|unknown"},
}
RULES = {
    "control_change": "读取30秒control_evidence中所问通道。delta=末值-初值；delta>T为increase，delta<-T为decrease，其余small_net_change，T取通道tolerance。quality不是valid时status=unknown，start/delta=null，net_direction=unknown，仅保留可用current。",
    "control_timing": "两个通道quality均为valid才可判断。首次变化指相对窗口初值首次偏离超过本通道tolerance的记录时间，直接读取first_change_at_s。任一首次变化为null则known/not_applicable；时间相差<=1秒为together，否则较小的负时间更早。任一通道不完整则unknown，两时间null。不是实际操作意图或开始时刻。",
    "control_command": "读取命令阶段通道。quality为valid时status=known，observed_activity表示窗口中有非idle阶段记录，last_phase是最新阶段，last_nonidle_at_s是最近非idle采样时刻。quality不是valid则unknown，activity和last_nonidle_at_s为null，只保留可用last_phase。阶段是采样记录，不代表按键次数，也不表示命令执行成功。",
    "control_state": "仅描述同一个过去30秒窗口。control_delta取控制通道delta；state_delta取30秒state信号delta。方向分别按各自tolerance判断。首次变化分别读取control_evidence和state_change_markers；相差<=1秒为together，较小时间更早。任一没有超阈值变化则known/not_applicable；任一通道缺失、不完整则unknown，所有数值null，两个方向unknown。不得声称因果、飞行员意图、操作正确或自动驾驶已经执行。",
}


def messages(row, task):
    result = copy.deepcopy(row["prompt"])
    result[0]["content"] += (
        "\n操作与状态联合问答协议 " + EXTENSION_VERSION +
        "。只返回JSON，顶层仅status、answer、facts。status为known或unknown；answer为简短中文，不输出推理。"
        "facts为扁平对象，必须逐字使用所有指定键名；不能添加其他字段；缺失数值为null。类型说明不是答案：" +
        json.dumps(SCHEMAS[task], ensure_ascii=False) + "\n判定规则：" + RULES[task] +
        "\n时间以当前为0，负数表示过去，-20秒早于-5秒。指令输入不等于姿态角或实际舵面；"
        "不要用航向变化替代方向舵输入，不要从手柄值断言舵面已经到位。answer必须与facts一致。"
    )
    return result


def numeric_tolerance(task, key, truth):
    if key.endswith("_at_s"):
        return .1
    if task == "control_state" and key == "state_delta":
        return {"altitude_ft": 5, "airspeed_kts": 1, "ground_speed_kts": 1,
                "vertical_speed_fpm": 50, "pitch_deg": .5, "roll_deg": .5,
                "heading_magnetic_deg": 1, "throttle_cmd": .01}.get(truth["state_field"], .001)
    return .005
