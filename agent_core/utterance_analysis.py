from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from .navigation_context import NAVIGATION_QUERY_FIELDS


class UtteranceAct(str, Enum):
    CANCEL = "cancel"
    EXPLANATION = "explanation"
    DECISION_QUERY = "decision_query"
    STATE_QUERY = "state_query"
    CONTROL_REQUEST = "control_request"
    CONTROL_UPDATE = "control_update"
    GOAL_EVENT = "goal_event"
    OTHER = "other"


@dataclass(frozen=True)
class UtteranceAnalysis:
    normalized_text: str
    acts: frozenset[UtteranceAct]
    state_fields: tuple[str, ...] = ()
    control_channels: tuple[str, ...] = ()
    control_goal: str | None = None
    targets: tuple[tuple[str, float], ...] = ()
    conditions: tuple[str, ...] = ()
    interrogative: bool = False
    explanatory: bool = False
    negated: bool = False
    confidence: float = 0.0

    def has(self, act: UtteranceAct) -> bool:
        return act in self.acts

    @property
    def requests_control(self) -> bool:
        return bool(
            self.acts
            & {
                UtteranceAct.CONTROL_REQUEST,
                UtteranceAct.CONTROL_UPDATE,
            }
        )

    @property
    def is_pure_state_query(self) -> bool:
        return self.has(UtteranceAct.STATE_QUERY) and not self.requests_control

    @property
    def is_explanatory_only(self) -> bool:
        return bool(
            self.acts & {UtteranceAct.EXPLANATION, UtteranceAct.DECISION_QUERY}
        ) and not self.requests_control

    @property
    def is_flight_related(self) -> bool:
        return bool(
            self.state_fields
            or self.control_channels
            or self.control_goal
            or self.acts
            & {
                UtteranceAct.CANCEL,
                UtteranceAct.STATE_QUERY,
                UtteranceAct.CONTROL_REQUEST,
                UtteranceAct.CONTROL_UPDATE,
                UtteranceAct.GOAL_EVENT,
            }
        )


STATE_FIELD_TERMS: dict[str, tuple[str, ...]] = {
    "altitude_ft": ("高度", "海拔", "多高", "altitude", "height", "how high"),
    "airspeed_kts": ("空速", "速度", "多快", "airspeed", "speed"),
    "ground_speed_kts": ("地速", "ground speed"),
    "vertical_speed_fpm": ("升降率", "垂直速度", "vertical speed"),
    "heading_true_deg": ("航向", "heading"),
    "pitch_deg": ("俯仰角", "仰角", "俯角", "当前俯仰", "pitch angle"),
    "roll_deg": ("横滚角", "坡度", "bank angle", "roll angle"),
    "throttle_cmd": ("油门位置", "油门状态", "throttle position", "throttle setting"),
    "flaps_ratio": ("襟翼位置", "襟翼状态", "flap position", "flaps position"),
    "gear_ratio": ("起落架状态", "gear status", "gear position"),
    "flight_state": ("飞行状态", "飞机状态", "当前状态", "现在状态", "flight state"),
    "navigation": ("导航状态", "导航仪表", "navigation status", "navigation instruments"),
    "hsi_source": ("导航源", "hsi 源", "hsi source", "navigation source", "nav source"),
    "nav_receivers": ("导航接收机", "nav radio", "nav receiver", "nav radios"),
    "nav1": ("nav1", "nav 1", "一号导航接收机"),
    "nav2": ("nav2", "nav 2", "二号导航接收机"),
    "vor": ("vor", "甚高频全向信标", "全向信标"),
    "adf1": ("ndb", "adf", "无方向信标", "自动定向机"),
    "ils": ("ils", "仪表着陆系统", "仪表着陆"),
    "localizer": ("localizer", "loc 偏差", "航向道"),
    "glideslope": ("glideslope", "glide slope", "gs 偏差", "下滑道"),
    "gps1": ("gps", "全球定位系统"),
    "cdi": ("cdi", "course deviation", "航道偏离", "偏航杆"),
    "obs": ("obs", "预选航道", "selected course"),
    "dme": ("dme", "测距仪", "distance measuring equipment"),
}

CONTROL_CHANNEL_TERMS: dict[str, tuple[str, ...]] = {
    "set_pitch_cmd": (
        "俯仰",
        "仰角",
        "俯角",
        "机头",
        "抬头",
        "低头",
        "压平",
        "拉平",
        "放平",
        "改平",
        "压低",
        "pitch",
        "nose",
    ),
    "set_roll_cmd": ("横滚", "坡度", "左转", "右转", "roll", "bank"),
    "set_rudder_cmd": ("方向舵", "脚舵", "偏航", "rudder", "yaw"),
    "set_throttle": ("油门", "推力", "动力", "功率", "throttle", "power"),
    "set_speedbrake": ("减速板", "扰流板", "speedbrake", "spoiler"),
    "set_flaps": ("襟翼", "flap", "flaps"),
    "set_gear": ("起落架", "landing gear", "gear"),
    "parkbrake": ("停留刹车", "停车刹车", "parking brake", "park brake"),
}

CANCEL_PHRASES = (
    "我来接管",
    "我来操纵",
    "停止操控",
    "停止控制",
    "取消机动",
    "退出自动控制",
    "my controls",
    "i have control",
    "stop controlling",
    "cancel maneuver",
    "cancel control sequence",
    "disengage control",
)
EXPLANATION_MARKERS = (
    "为什么",
    "为何",
    "怎么",
    "如何",
    "解释",
    "原因",
    "why",
    "how do i",
    "how can i",
    "how should i",
    "what if",
    "explain",
    "reason",
)
DECISION_MARKERS = (
    "是否应该",
    "应不应该",
    "是否需要",
    "要不要",
    "该不该",
    "should i",
    "should we",
    "should you",
    "should the",
    "do we need",
    "is it necessary",
)
CONFIRMATION_QUERY_MARKERS = (
    "了吗",
    "了没",
    "有没有",
    "是否",
    "did we",
    "have we",
    "has it",
    "is the target",
)
CONTROL_REQUEST_HELPERS = (
    "帮我",
    "替我",
    "请你",
    "请帮",
    "能不能帮",
    "可以帮",
    "please",
    "can you",
    "could you",
)
STATE_QUERY_MARKERS = (
    "播报",
    "报告",
    "告诉",
    "读取",
    "查看",
    "显示",
    "多少",
    "多高",
    "多快",
    "是什么",
    "怎么样",
    "如何",
    "当前",
    "现在",
    "report",
    "read",
    "show",
    "tell me",
    "what is",
    "what's",
    "current",
    "how high",
    "how fast",
)
CONTROL_ACTION_MARKERS = (
    "保持",
    "设定",
    "设置",
    "调整",
    "改成",
    "改为",
    "增加",
    "降低",
    "加大",
    "减小",
    "收起",
    "收回",
    "放下",
    "放出",
    "松开",
    "释放",
    "爬升",
    "下降",
    "改平",
    "压平",
    "拉平",
    "放平",
    "抬头",
    "低头",
    "压低",
    "转向",
    "偏转",
    "左转",
    "右转",
    "加速",
    "减速",
    "停止爬升",
    "停止下降",
    "hold",
    "maintain",
    "set",
    "adjust",
    "change",
    "increase",
    "reduce",
    "retract",
    "extend",
    "release",
    "climb",
    "descend",
    "level",
    "pitch up",
    "pitch down",
    "turn",
    "accelerate",
    "decelerate",
    "stop climbing",
    "stop descending",
    "加满",
    "全开",
    "full power",
    "full throttle",
)
UPDATE_MARKERS = (
    "修正",
    "改成",
    "改为",
    "不要再",
    "别再",
    "停止爬升",
    "停止下降",
    "太快",
    "太慢",
    "机头太高",
    "机头太低",
    "不对",
    "反了",
    "correct",
    "change to",
    "change the target",
    "instead",
    "too fast",
    "too slow",
    "nose too high",
    "nose too low",
    "wrong direction",
    "stop climbing",
    "stop descending",
)
GOAL_EVENT_MARKERS = (
    "已到达",
    "已经到达",
    "到达目标",
    "达到目标",
    "已经到了",
    "目标已到",
    "target reached",
    "reached the target",
    "already there",
)
NEGATED_REQUEST_MARKERS = (
    "我不需要",
    "不要",
    "别",
    "不用",
    "不必",
    "无需",
    "别帮我",
    "do not",
    "don't",
    "never",
    "do not need",
    "don't need",
    "no need",
)
NEGATED_GOAL_EVENT_MARKERS = (
    "还没",
    "尚未",
    "没有到达",
    "没到达",
    "未到达",
    "not reached",
    "haven't reached",
    "have not reached",
    "didn't reach",
    "did not reach",
)
STOP_DIRECTIVE_MARKERS = (
    "不要继续",
    "不要再",
    "别再",
    "停止爬升",
    "停止下降",
    "stop climbing",
    "stop descending",
)
CONDITION_MARKERS = ("直到", "到", "一旦", "当", "until", "when", "once")


def normalize_utterance(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").strip().lower()
    return re.sub(r"\s+", " ", normalized)


def _contains_any(text: str, terms: Iterable[str]) -> bool:
    return any(term in text for term in terms)


def _matched_keys(text: str, mapping: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(key for key, terms in mapping.items() if _contains_any(text, terms))


def _extract_targets(text: str) -> tuple[tuple[str, float], ...]:
    targets: dict[str, float] = {}
    patterns = (
        ("altitude_ft", r"(-?\d+(?:\.\d+)?)\s*(?:英尺|ft\b|feet\b)"),
        ("airspeed_kts", r"(-?\d+(?:\.\d+)?)\s*(?:节|kt\b|kts\b|knot(?:s)?\b)"),
        ("throttle_ratio", r"(?:油门|throttle)[^\d-]{0,12}(-?\d+(?:\.\d+)?)\s*%"),
    )
    for field, pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = float(match.group(1))
            targets[field] = value / 100.0 if field == "throttle_ratio" else value
    degree_match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:度|degrees?\b)", text)
    if degree_match:
        value = float(degree_match.group(1))
        if _contains_any(text, ("航向", "heading")):
            targets["heading_true_deg"] = value
        elif _contains_any(text, ("俯仰", "仰角", "俯角", "pitch", "机头", "nose")):
            targets["pitch_deg"] = value
        elif _contains_any(text, ("横滚", "坡度", "roll", "bank")):
            targets["roll_deg"] = value
    return tuple(targets.items())


def _control_goal(
    text: str,
    targets: tuple[tuple[str, float], ...] = (),
) -> str | None:
    target_fields = {field for field, _value in targets}
    if _contains_any(
        text,
        (
            "改平",
            "压平",
            "拉平",
            "放平",
            "停止爬升",
            "停止下降",
            "level off",
            "level the nose",
            "stop climbing",
            "stop descending",
        ),
    ):
        return "level_pitch"
    if _contains_any(text, ("爬升", "climb")):
        return "climb"
    if _contains_any(text, ("下降", "descend")):
        return "descend"
    if _contains_any(text, ("加速", "减速", "accelerate", "decelerate")):
        return "change_airspeed"
    if _contains_any(text, ("转向", "转弯", "偏转", "turn")) and _contains_any(
        text,
        ("航向", "heading", "向北", "向南", "向东", "向西", "north", "south", "east", "west"),
    ):
        return "turn_heading"
    if _contains_any(text, ("保持空速", "维持空速", "hold airspeed", "maintain airspeed")):
        return "hold_airspeed"
    if _contains_any(text, ("保持高度", "维持高度", "hold altitude", "maintain altitude")):
        return "hold_altitude"
    if _contains_any(text, ("保持航向", "维持航向", "hold heading", "maintain heading")):
        return "hold_heading"
    if "airspeed_kts" in target_fields and _contains_any(
        text,
        ("保持", "维持", "设定", "设置", "调整", "hold", "maintain", "set", "adjust"),
    ):
        return "hold_airspeed"
    if "altitude_ft" in target_fields and _contains_any(
        text,
        ("保持", "维持", "设定", "设置", "调整", "hold", "maintain", "set", "adjust"),
    ):
        return "hold_altitude"
    if "heading_true_deg" in target_fields and _contains_any(
        text,
        ("航向", "heading"),
    ):
        return "turn_heading"
    if _contains_any(text, ("稳定", "stabilize")):
        return "stabilize"
    if _contains_any(text, UPDATE_MARKERS) and _contains_any(
        text,
        ("目标", "target", "英尺", "feet", "ft", "节", "knot", "kt"),
    ):
        return "update_target"
    return None


def analyze_utterance(
    text: str,
    *,
    has_active_task: bool = False,
    additional_state_query_terms: Iterable[str] = (),
) -> UtteranceAnalysis:
    normalized = normalize_utterance(text)
    if not normalized:
        return UtteranceAnalysis(normalized, frozenset({UtteranceAct.OTHER}))

    state_fields = list(_matched_keys(normalized, STATE_FIELD_TERMS))
    if re.search(r"\bnav\b", normalized) and "nav_receivers" not in state_fields:
        state_fields.append("nav_receivers")
    if (
        "localizer" in state_fields
        and "heading_true_deg" in state_fields
        and not _contains_any(
            normalized,
            ("飞机航向", "当前航向", "实际航向", "aircraft heading", "current heading"),
        )
    ):
        state_fields.remove("heading_true_deg")
    control_channels = _matched_keys(normalized, CONTROL_CHANNEL_TERMS)
    targets = _extract_targets(normalized)
    for field, _value in targets:
        if field in STATE_FIELD_TERMS and field not in state_fields:
            state_fields.append(field)
    goal = _control_goal(normalized, targets)
    conditions = tuple(marker for marker in CONDITION_MARKERS if marker in normalized)

    explanatory = _contains_any(normalized, EXPLANATION_MARKERS)
    helper_request = _contains_any(normalized, CONTROL_REQUEST_HELPERS)
    mentions_goal_event = _contains_any(normalized, GOAL_EVENT_MARKERS)
    confirmation_query = mentions_goal_event and _contains_any(
        normalized, CONFIRMATION_QUERY_MARKERS
    )
    decision_query = (
        _contains_any(normalized, DECISION_MARKERS) or confirmation_query
    ) and not helper_request
    interrogative = (
        explanatory
        or decision_query
        or normalized.endswith(("?", "？", "吗"))
        or _contains_any(normalized, ("what ", "how ", "can you", "could you", "能不能"))
    )
    stop_directive = _contains_any(normalized, STOP_DIRECTIVE_MARKERS)
    negated = _contains_any(normalized, NEGATED_REQUEST_MARKERS) and not stop_directive
    negated_goal_event = _contains_any(normalized, NEGATED_GOAL_EVENT_MARKERS)
    cancel_candidate = (
        _contains_any(normalized, CANCEL_PHRASES)
        and not explanatory
        and not decision_query
        and not negated
    )

    query_terms = tuple(STATE_QUERY_MARKERS) + tuple(additional_state_query_terms)
    navigation_fields = set(state_fields) & NAVIGATION_QUERY_FIELDS
    navigation_query = bool(navigation_fields) and (
        interrogative
        or _contains_any(normalized, query_terms)
        or _contains_any(
            normalized,
            ("状态", "信号", "频率", "指示", "偏差", "距离", "status", "signal", "frequency"),
        )
    )
    state_query = bool(state_fields) and (
        _contains_any(normalized, query_terms) or navigation_query
    )
    action_marker = _contains_any(normalized, CONTROL_ACTION_MARKERS)
    implicit_numeric_control = bool(
        control_channels and targets and not state_query and not interrogative
    )
    update_marker = _contains_any(normalized, UPDATE_MARKERS)
    goal_event = (
        has_active_task
        and mentions_goal_event
        and bool(state_fields or targets)
        and not explanatory
        and not decision_query
        and not negated_goal_event
    )

    control_candidate = bool(
        (action_marker and (control_channels or goal))
        or (helper_request and control_channels)
        or implicit_numeric_control
        or (has_active_task and update_marker and (state_fields or control_channels or targets))
    )
    control_candidate = (
        control_candidate
        and not cancel_candidate
        and not explanatory
        and not decision_query
        and not negated
    )

    acts: set[UtteranceAct] = set()
    if cancel_candidate:
        acts.add(UtteranceAct.CANCEL)
    if state_query:
        acts.add(UtteranceAct.STATE_QUERY)
    if explanatory:
        acts.add(UtteranceAct.EXPLANATION)
    elif decision_query:
        acts.add(UtteranceAct.DECISION_QUERY)
    if goal_event:
        acts.add(UtteranceAct.GOAL_EVENT)
    if control_candidate:
        acts.add(
            UtteranceAct.CONTROL_UPDATE
            if has_active_task
            else UtteranceAct.CONTROL_REQUEST
        )
    if not acts:
        acts.add(UtteranceAct.OTHER)

    confidence = 0.95 if control_candidate or state_query or goal_event else 0.9
    if acts == {UtteranceAct.OTHER}:
        confidence = 0.4
    return UtteranceAnalysis(
        normalized_text=normalized,
        acts=frozenset(acts),
        state_fields=tuple(state_fields),
        control_channels=control_channels,
        control_goal=goal,
        targets=targets,
        conditions=conditions,
        interrogative=interrogative,
        explanatory=explanatory,
        negated=negated,
        confidence=confidence,
    )
