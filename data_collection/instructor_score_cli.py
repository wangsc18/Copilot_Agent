"""教员打分 CLI：回放事件状态+对话，教员对学员在该关键事件的整体表现打分。

不要求理想操作，只打分(1-5)+可选短评。结果写回 events/<event_id>.json。
打分作为奖励/排序信号用于 RM 训练与 DPO（见 docs/CO_PILOT_FINETUNE_STRATEGY.md §2）。

用法:
  python data_collection/instructor_score_cli.py            # 列出未打分事件，交互选择
  python data_collection/instructor_score_cli.py <event_id> # 直接打分指定事件
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENTS_DIR = PROJECT_ROOT / "data_collection" / "events"


def _load_event(event_id: str) -> dict | None:
    p = EVENTS_DIR / f"{event_id}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _save_event(ev: dict) -> None:
    (EVENTS_DIR / f"{ev['event_id']}.json").write_text(
        json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _fmt(k: str, snap: dict, unit: str = "") -> str:
    v = snap.get(k)
    return f"{v:.0f}{unit}" if isinstance(v, (int, float)) else "-"


def _summarize_state(snap: dict) -> str:
    return (
        f"  ALT {_fmt('altitude_ft', snap, 'ft')} | IAS {_fmt('airspeed_kts', snap, 'kt')} "
        f"| GS {_fmt('ground_speed_kts', snap, 'kt')} | VSI {_fmt('vertical_speed_fpm', snap, 'fpm')} "
        f"| HDG {_fmt('heading_true_deg', snap)} | PITCH {_fmt('pitch_deg', snap)} "
        f"| ROLL {_fmt('roll_deg', snap)} | THR {_fmt('throttle_cmd', snap)} "
        f"| GEAR {_fmt('gear_ratio', snap)} | FLAPS {_fmt('flaps_ratio', snap)}"
    )


def _print_event(ev: dict) -> None:
    print("\n" + "=" * 70)
    print(f"Event: {ev['event_id']}")
    print(f"Type:  {ev['event_type']}  | window: {ev['t_start_ms']} -> {ev['t_end_ms']} ms")
    traj = ev.get("state_trajectory") or []
    if traj:
        print(f"State trajectory ({len(traj)} samples) — first / mid / last:")
        for idx in (0, len(traj) // 2, len(traj) - 1):
            print(_summarize_state(traj[idx].get("snapshot", {})))
    dlg = ev.get("dialogue") or []
    if dlg:
        print(f"Dialogue ({len(dlg)} msgs):")
        for m in dlg:
            print(f"  [{m.get('role')}] {m.get('text')}")
    else:
        print("Dialogue: (none)")
    if ev.get("instructor_score") is not None:
        print(f"已有打分: {ev['instructor_score']}  评论: {ev.get('instructor_comment') or '(无)'}")
    print("=" * 70)


def _score_interactive(ev: dict) -> bool:
    """返回 True 表示继续，False 表示退出。"""
    _print_event(ev)
    try:
        raw = input("打分 (1-5 整数，回车跳过，q 退出): ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    if raw.lower() == "q":
        return False
    if not raw:
        print("[skip] no score entered")
        return True
    try:
        score = int(raw)
        if not 1 <= score <= 5:
            print("[error] score must be 1-5")
            return True
    except ValueError:
        print("[error] invalid integer")
        return True
    try:
        comment = input("短评 (可选，回车跳过): ").strip()
    except (EOFError, KeyboardInterrupt):
        comment = ""
    ev["instructor_score"] = score
    ev["instructor_comment"] = comment or None
    _save_event(ev)
    print(f"[saved] {ev['event_id']} -> score={score}")
    return True


def main(argv: list[str]) -> int:
    if not EVENTS_DIR.exists():
        print(f"[error] events dir not found: {EVENTS_DIR}")
        print("请先运行 segment_events.py 生成事件。")
        return 2
    if len(argv) > 1:
        ev = _load_event(argv[1])
        if ev is None:
            print(f"[error] event not found: {argv[1]}")
            return 2
        _score_interactive(ev)
        return 0
    pending: list[str] = []
    for p in sorted(EVENTS_DIR.glob("*.json")):
        ev = json.loads(p.read_text(encoding="utf-8"))
        if ev.get("instructor_score") is None:
            pending.append(ev["event_id"])
    if not pending:
        print("[info] no pending (unscored) events")
        return 0
    print(f"{len(pending)} unscored events:")
    for i, eid in enumerate(pending):
        print(f"  [{i}] {eid}")
    try:
        sel = input("选择序号 (回车退出): ").strip()
    except (EOFError, KeyboardInterrupt):
        return 0
    if not sel:
        return 0
    try:
        eid = pending[int(sel)]
    except (ValueError, IndexError):
        print("[error] invalid selection")
        return 2
    ev = _load_event(eid)
    if ev is not None:
        _score_interactive(ev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
