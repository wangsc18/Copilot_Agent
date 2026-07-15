"""事件分割：把采集会话切成关键事件，供打分与蒸馏。

自动识别两种采集来源：
  1) C++ 插件（飞行学校）：states.jsonl 为 {"t_ms","datarefs":{...}}；
     instructor_marks.jsonl 为事件主源（event_start/event_end + 可选 score）。
  2) Python data_collector（本地 Co-Pilot）：states.jsonl 为 {"t_ms","snapshot":{...},"controls":{...}}；
     无 instructor_marks 时回退到 SOP 阶段切换 + 风险规则自动分段。

数据根目录可用环境变量 DATA_COLLECTION_DIR 覆盖（默认 <项目>/data_collection）。
处理飞行学校数据时，把 <X-Plane>/CoPilotDataCollector 拷到本项目 data_collection/，
或设 DATA_COLLECTION_DIR=<X-Plane>/CoPilotDataCollector。

用法:
  python data_collection/segment_events.py <session_id>
  python data_collection/segment_events.py --all
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DC_ROOT = Path(os.getenv("DATA_COLLECTION_DIR") or (PROJECT_ROOT / "data_collection"))
RISK_EVENTS = {"stall_risk", "overspeed_risk", "unstable_approach", "runway_excursion_risk"}


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _load_scores(path: Path) -> dict:
    """读 score_ui.py 写的事后打分 scores.json → {name@t0: item}。"""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    items = data if isinstance(data, list) else list(data.values())
    out: dict[str, dict] = {}
    for it in items:
        key = f"{it.get('event_name', '')}@{int(it.get('t_start_ms', 0) or 0)}"
        out[key] = it
    return out


def _make_event(session_id, event_type, t0, t1, states, dialogue,
                score=None, comment=None, risk_outcome=False):
    traj = [s for s in states if t0 - 1000 <= int(s.get("t_ms", 0)) <= t1 + 1000]
    dlg = [d for d in dialogue if t0 - 1000 <= int(d.get("t_ms", 0)) <= t1 + 1000]
    return {
        "event_id": f"{session_id}-{event_type}-{t0}",
        "session_id": session_id,
        "event_type": event_type,
        "t_start_ms": t0,
        "t_end_ms": t1,
        "state_trajectory": traj,
        "dialogue": dlg,
        "instructor_score": score,
        "instructor_comment": comment,
        "risk_outcome": risk_outcome,
    }


def _segment_by_marks(session_id, states, marks, dialogue):
    """C++ 插件：用 instructor_marks 的 event_start/event_end 配对为主事件源。"""
    events = []
    cur = None  # (name, t0)
    for m in marks:
        kind = m.get("kind")
        t = int(m.get("t_ms", 0))
        if kind == "event_start":
            cur = (m.get("event_name") or "unnamed", t)
        elif kind == "event_end" and cur is not None:
            name, t0 = cur
            events.append(_make_event(session_id, name, t0, t, states, dialogue,
                                      score=m.get("score"), comment=m.get("comment")))
            cur = None
    if cur is not None:  # 会话中途结束、未点 Event End：截到末尾
        name, t0 = cur
        t1 = int(states[-1].get("t_ms", t0)) if states else t0
        events.append(_make_event(session_id, name, t0, t1, states, dialogue))
    return events


def _segment_auto(session_id, raw_states, dialogue):
    """Python data_collector：无 marks 时回退到 SOP 阶段 + 风险自动分段。"""
    from agent_core.copilot_core import FlightSnapshot
    from agent_core.copilot_situation import SituationInferenceEngine
    from agent_core.sop_workflow import SopWorkflowEngine

    samples: list[tuple[int, FlightSnapshot]] = []
    for rec in raw_states:
        snap_d = rec.get("snapshot")
        if not isinstance(snap_d, dict):
            continue
        try:
            snap = FlightSnapshot(**snap_d)
        except Exception:
            continue
        samples.append((int(rec.get("t_ms", snap.timestamp_s * 1000)), snap))
    samples.sort(key=lambda x: x[0])
    if not samples:
        return []

    sit_engine = SituationInferenceEngine()
    wf_engine = SopWorkflowEngine()
    events: list[dict] = []
    cur_stage: str | None = None
    stage_start = 0
    active: dict[str, int] = {}

    def win(arr, latest, seconds):
        cutoff = latest.timestamp_s - seconds
        return [x for x in arr if x.timestamp_s >= cutoff]

    for i, (t_ms, snap) in enumerate(samples):
        hist = [s for _, s in samples[: i + 1]]
        sit = sit_engine.infer(snap, win(hist, snap, 10.0), win(hist, snap, 30.0))
        rep = wf_engine.infer_report(sit, snap)
        if rep.stage_id != cur_stage:
            if cur_stage is not None:
                events.append(_make_event(session_id, f"stage:{cur_stage}",
                                          samples[stage_start][0], t_ms, raw_states, dialogue))
            cur_stage = rep.stage_id
            stage_start = i
        for r in sit.risks:
            if r in RISK_EVENTS and r not in active:
                active[r] = t_ms
        for r in list(active.keys()):
            if r not in sit.risks:
                events.append(_make_event(session_id, f"risk:{r}", active.pop(r), t_ms,
                                          raw_states, dialogue, risk_outcome=True))
    if cur_stage is not None:
        events.append(_make_event(session_id, f"stage:{cur_stage}",
                                  samples[stage_start][0], samples[-1][0], raw_states, dialogue))
    return events


def segment_session(session_id: str) -> int:
    sd = DC_ROOT / "sessions" / session_id
    if not sd.exists():
        print(f"[skip] session not found: {session_id}")
        return 0
    states = _load_jsonl(sd / "states.jsonl")
    marks = _load_jsonl(sd / "instructor_marks.jsonl")
    dialogue = _load_jsonl(sd / "dialogue.jsonl")
    if marks:
        events = _segment_by_marks(session_id, states, marks, dialogue)
        mode = "instructor_marks"
    else:
        events = _segment_auto(session_id, states, dialogue)
        mode = "auto(situation)"
    if not events:
        print(f"[skip] no events: {session_id}")
        return 0
    # 合并事后打分（score_ui.py 写的 scores.json 覆盖插件内即时打分）
    scores = _load_scores(sd / "scores.json")
    if scores:
        for ev in events:
            key = f"{ev.get('event_type', '')}@{int(ev.get('t_start_ms', 0) or 0)}"
            sc = scores.get(key)
            if sc:
                ev["instructor_score"] = sc.get("score")
                ev["instructor_comment"] = sc.get("comment")
    out = DC_ROOT / "events"
    out.mkdir(parents=True, exist_ok=True)
    for ev in events:
        (out / f"{ev['event_id']}.json").write_text(
            json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"[ok] {session_id}: {len(events)} events ({mode}) -> {out}")
    return len(events)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: segment_events.py <session_id> | --all")
        print(f"       (DATA_COLLECTION_DIR={DC_ROOT})")
        return 2
    if argv[1] == "--all":
        sessions_dir = DC_ROOT / "sessions"
        if not sessions_dir.exists():
            print("[info] no sessions dir")
            return 0
        total = sum(segment_session(d.name) for d in sorted(sessions_dir.iterdir()) if d.is_dir())
        print(f"[done] total events: {total}")
        return 0
    segment_session(argv[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
