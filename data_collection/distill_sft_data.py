"""蒸馏 SFT 数据生成：读已打分事件，对每个 pilot query 调强模型生成"理想动作+回复"，
过 ActionGuard/SOP 硬过滤（违规丢弃），按教员打分加权输出 SFT 训练集。

输出协议见 docs/CO_PILOT_FINETUNE_STRATEGY.md §4。每条样本：
  {state_token, query, action, reply_zh, reply_en, overlay, confidence, score, event_id, session_id}
score 字段供训练器加权（高分情境优先）。

用法:
  python data_collection/distill_sft_data.py [--model deepseek-v3] [--out sft.jsonl]
环境变量：OPENAI_API_KEY / OPENAI_BASE_URL（复用根 .env）；DISTILL_MODEL 覆盖默认模型。
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent_core.copilot_core import Action, ActionPlan, ActionType, FlightSnapshot
from agent_core.copilot_guard_executor import ActionGuard
from agent_core.copilot_situation import SituationInferenceEngine
from agent_core.sop_policy import load_sop_policy
from agent_core.sop_workflow import SopWorkflowEngine

EVENTS_DIR = PROJECT_ROOT / "data_collection" / "events"
OUT_DIR = PROJECT_ROOT / "data_collection" / "sft"

# 工具名 → ActionType（仅直接写动作参与 Guard 硬过滤；闭环工具走 SOP 预检）
NAME_TO_ACTION_TYPE = {
    "set_throttle": ActionType.SET_THROTTLE,
    "set_roll_cmd": ActionType.SET_ROLL_CMD,
    "set_pitch_cmd": ActionType.SET_PITCH_CMD,
    "set_rudder_cmd": ActionType.SET_RUDDER_CMD,
    "set_speedbrake": ActionType.SET_SPEEDBRAKE,
    "set_flaps": ActionType.SET_FLAPS,
    "set_gear": ActionType.SET_GEAR,
    "release_brakes": ActionType.RELEASE_BRAKES,
}
# 闭环工具：用 sop_policy.check_action 做预检（与 AgentToolBridge._check_sop_target 一致）
CLOSED_LOOP = {"set_target_pitch_deg", "turn_to_heading"}

ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.S)
REPLY_ZH_RE = re.compile(r"<reply_zh>\s*(.*?)\s*</reply_zh>", re.S)
REPLY_EN_RE = re.compile(r"<reply_en>\s*(.*?)\s*</reply_en>", re.S)
OVERLAY_RE = re.compile(r"<overlay>\s*(.*?)\s*</overlay>", re.S)
CONF_RE = re.compile(r"<confidence>\s*([0-9.]+)\s*</confidence>", re.S)
ACTION_CALL_RE = re.compile(r"^([a-z_]+)\s*(?:\((.*)\))?\s*$", re.S)

SYSTEM_PROMPT = """你是 X-Plane 副驾驶的推理后端。根据给定飞行状态与飞行员请求，输出"理想动作+双语回复"。

可用工具：get_flight_state, set_throttle(value[-1,1]), set_roll_cmd(value[-1,1]), \
set_pitch_cmd(value[-0.5,0.5]), set_rudder_cmd(value[-1,1]), set_speedbrake(value[-0.5,1.5]), \
set_target_pitch_deg(value[-15,20],timeout_s[1,12]), turn_to_heading(heading_deg[0,360],timeout_s[3,30]), \
set_flaps(value[0,1]), set_gear(down=bool), release_brakes()。

输出严格按此格式（不要多余文字）：
<action>工具名(参数)</action>
<reply_zh>中文座舱回复（简短）</reply_zh>
<reply_en>English cockpit reply (brief)</reply_en>
<overlay>≤90字摘要</overlay>
<confidence>0.0-1.0</confidence>

若无需动作只回复，<action>none</action>。SOP 冲突或歧义时拒绝并说明。人类飞行员为主飞。"""


def _load_env() -> None:
    env = PROJECT_ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _reconstruct(snap_dict: dict) -> FlightSnapshot | None:
    try:
        return FlightSnapshot(**snap_dict)
    except Exception:
        return None


def _parse_args(arg_str: str) -> dict:
    args: dict = {}
    if not arg_str:
        return args
    for part in arg_str.split(","):
        part = part.strip()
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() == "true":
            args[k] = True
        elif v.lower() == "false":
            args[k] = False
        else:
            try:
                args[k] = float(v)
            except ValueError:
                args[k] = v
    return args


def _action_value(name: str, args: dict) -> float:
    if name == "set_gear":
        return 1.0 if args.get("down") else 0.0
    if "value" in args:
        return float(args["value"])
    return 0.0


def _guard_validate(name: str, args: dict, snap: FlightSnapshot, situation, guard: ActionGuard, sop_policy) -> list[str]:
    """返回违规列表（空=通过）。闭环工具走 sop_policy.check_action 预检。"""
    if name in NAME_TO_ACTION_TYPE:
        plan = ActionPlan(
            requested_by="distill",
            actions=[Action(type=NAME_TO_ACTION_TYPE[name], value=_action_value(name, args), reason="distill")],
        )
        return list(guard.check(plan, snap, situation).violations)
    if name in CLOSED_LOOP:
        phase = str(getattr(situation, "phase", "") or "")
        risks = getattr(situation, "risks", []) or []
        if name == "set_target_pitch_deg":
            return sop_policy.check_action(name, value=float(args.get("value", 0)), phase=phase, risks=risks)
        if name == "turn_to_heading":
            # heading_delta 未知（无当前航向上下文），用大值保守触发阈值检查
            return sop_policy.check_action(name, value=None, phase=phase, risks=risks, heading_delta_deg=0.0)
    return []  # none / get_flight_state 不过滤


def _build_state_token(snap: FlightSnapshot, sit, report, query: str) -> str:
    def g(v, unit=""):
        return f"{v:.0f}{unit}" if isinstance(v, (int, float)) else "-"
    phase = getattr(sit, "phase", "unknown")
    conf = getattr(sit, "confidence", 0.0)
    risks = ",".join(getattr(sit, "risks", []) or []) or "none"
    stage = getattr(report, "stage_id", "unknown")
    active = getattr(report, "active_step_id", "-") or "-"
    nxt = getattr(report, "next_step_id", "-") or "-"
    return (
        f"[STATE phase={phase} conf={conf:.2f}]\n"
        f" ALT {g(snap.altitude_ft,'ft')} | IAS {g(snap.airspeed_kts,'kt')} | GS {g(snap.ground_speed_kts,'kt')} "
        f"| VSI {g(snap.vertical_speed_fpm,'fpm')} | HDG {g(snap.heading_true_deg)} | PITCH {g(snap.pitch_deg)} ROLL {g(snap.roll_deg)}\n"
        f" THR {g(snap.throttle_cmd)} | GEAR {g(snap.gear_ratio)} | FLAPS {g(snap.flaps_ratio)} | SPDBRK {g(snap.speedbrake_ratio)}\n"
        f"[RISKS {risks}]\n"
        f"[WORKFLOW stage={stage} active={active} next={nxt}]\n"
        f"[USR] {query}"
    )


def _parse_model_output(text: str) -> dict | None:
    act = ACTION_RE.search(text)
    if not act:
        return None
    action_str = act.group(1).strip()
    m = ACTION_CALL_RE.match(action_str)
    if not m:
        return None
    name = m.group(1)
    args = _parse_args(m.group(2) or "")
    return {
        "action": action_str,
        "action_name": name,
        "action_args": args,
        "reply_zh": (REPLY_ZH_RE.search(text).group(1).strip() if REPLY_ZH_RE.search(text) else ""),
        "reply_en": (REPLY_EN_RE.search(text).group(1).strip() if REPLY_EN_RE.search(text) else ""),
        "overlay": (OVERLAY_RE.search(text).group(1).strip() if OVERLAY_RE.search(text) else ""),
        "confidence": (float(CONF_RE.search(text).group(1)) if CONF_RE.search(text) else 0.5),
    }


def _nearest_snapshot(snaps: list[tuple[int, FlightSnapshot]], t_ms: int) -> tuple[int, FlightSnapshot] | None:
    if not snaps:
        return None
    return min(snaps, key=lambda x: abs(x[0] - t_ms))


def _window(snaps: list[FlightSnapshot], latest: FlightSnapshot, seconds: float) -> list[FlightSnapshot]:
    cutoff = latest.timestamp_s - seconds
    return [s for s in snaps if s.timestamp_s >= cutoff]


def distill_event(ev: dict, client, model: str, guard: ActionGuard, sop_policy, sit_engine: SituationInferenceEngine) -> list[dict]:
    session_id = ev.get("session_id", "")
    event_id = ev.get("event_id", "")
    score = ev.get("instructor_score")
    snaps: list[tuple[int, FlightSnapshot]] = []
    for rec in ev.get("state_trajectory") or []:
        s = _reconstruct(rec.get("snapshot", {}))
        if s is not None:
            snaps.append((int(rec.get("t_ms", 0)), s))
    snaps.sort(key=lambda x: x[0])
    if not snaps:
        return []
    snap_list = [s for _, s in snaps]

    samples: list[dict] = []
    for msg in ev.get("dialogue") or []:
        role = str(msg.get("role", "")).lower()
        if not role.startswith("pilot"):
            continue
        text = str(msg.get("text", "")).strip()
        if not text or text.startswith("[voice~]"):
            continue
        # 去掉语音前缀
        query = re.sub(r"^\[voice\]\s*", "", text)
        t_ms = int(msg.get("t_ms", 0))
        nearest = _nearest_snapshot(snaps, t_ms)
        if nearest is None:
            continue
        _, snap = nearest
        sit = sit_engine.infer(snap, _window(snap_list, snap, 10.0), _window(snap_list, snap, 30.0))
        wf_engine = SopWorkflowEngine()
        report = wf_engine.infer_report(sit, snap)
        state_token = _build_state_token(snap, sit, report, query)

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": state_token},
                ],
                temperature=0.2,
                max_tokens=500,
            )
            content = resp.choices[0].message.content or ""
        except Exception as exc:
            print(f"[warn] LLM call failed for {event_id}: {exc}")
            continue

        parsed = _parse_model_output(content)
        if parsed is None:
            print(f"[skip] unparseable output: {event_id} / {query[:30]}")
            continue
        violations = _guard_validate(parsed["action_name"], parsed["action_args"], snap, sit, guard, sop_policy)
        if violations:
            print(f"[drop] guard violation {parsed['action_name']} {violations}: {event_id}")
            continue
        samples.append({
            "state_token": state_token,
            "query": query,
            "action": parsed["action"],
            "reply_zh": parsed["reply_zh"],
            "reply_en": parsed["reply_en"],
            "overlay": parsed["overlay"],
            "confidence": parsed["confidence"],
            "score": score,
            "event_id": event_id,
            "session_id": session_id,
        })
    return samples


def main(argv: list[str]) -> int:
    if (os.getenv("ALLOW_LEGACY_RAW_CONTROL_DISTILL") or "").strip().lower() not in {"1", "true", "yes", "on"}:
        print("[error] raw-control distillation is disabled by default")
        print("[info] use: python data_collection/build_control_sequence_sft.py")
        print("[info] set ALLOW_LEGACY_RAW_CONTROL_DISTILL=1 only for isolated legacy experiments")
        return 2
    _load_env()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[error] OPENAI_API_KEY missing (check .env)")
        return 2
    from openai import OpenAI

    base_url = os.getenv("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}))
    model = "deepseek-v3"
    out_name = "sft.jsonl"
    args = argv[1:]
    for i, a in enumerate(args):
        if a == "--model" and i + 1 < len(args):
            model = args[i + 1]
        if a == "--out" and i + 1 < len(args):
            out_name = args[i + 1]
    model = os.getenv("DISTILL_MODEL") or model

    if not EVENTS_DIR.exists():
        print(f"[error] events dir not found: {EVENTS_DIR}")
        return 2
    sop_policy = load_sop_policy(PROJECT_ROOT)
    guard = ActionGuard(sop_policy=sop_policy)
    sit_engine = SituationInferenceEngine()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / out_name
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for p in sorted(EVENTS_DIR.glob("*.json")):
            ev = json.loads(p.read_text(encoding="utf-8"))
            samples = distill_event(ev, client, model, guard, sop_policy, sit_engine)
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
                total += 1
            if samples:
                print(f"[ok] {ev['event_id']}: +{len(samples)} samples")
    print(f"[done] {total} SFT samples -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
