"""扫描已采集会话，统计真人实际触发过哪些操纵（Phase B：收敛最终动作集）。

读 <DATA_COLLECTION_DIR>/sessions/*/  下：
  controls.jsonl     8 个控制通道的连续值（10Hz）→ 看每通道是否被实际操作过（值域/波动）
  input_events.jsonl 动作变化事件：
       {"t_ms","tool":<工具>,"value":..}      = 控制通道变化
       {"t_ms","dataref":<dref>,"new":..,..}   = 状态/系统 dataref 变化（含全集候选扫描项）

输出每个 tool/dataref 的变化次数 + 值域，按变化次数排序。
最终动作集 = control_catalog.md 全集 ∩ 这里"实际变化"的项；从未出现的可删。

用法:
  python data_collection/infer_used_controls.py [DATA_COLLECTION_DIR]
  （默认 <项目>/data_collection；可指向 <X-Plane>/CoPilotDataCollector）
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DC = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "data_collection")


def _load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _new_stat() -> dict:
    return {"n": 0, "vmin": None, "vmax": None, "first": None, "last": None}


def _add(s: dict, t, v) -> None:
    s["n"] += 1
    if s["first"] is None:
        s["first"] = t
    s["last"] = t
    if isinstance(v, (int, float)):
        s["vmin"] = v if s["vmin"] is None else min(s["vmin"], v)
        s["vmax"] = v if s["vmax"] is None else max(s["vmax"], v)


def main() -> int:
    sessions_dir = DC / "sessions"
    if not sessions_dir.exists():
        print(f"[err] no sessions dir: {sessions_dir}")
        return 1

    tool_stat: dict[str, dict] = collections.defaultdict(_new_stat)
    dref_stat: dict[str, dict] = collections.defaultdict(_new_stat)
    chan_vals: dict[str, list[float]] = collections.defaultdict(list)
    n_sessions = 0

    for sd in sorted(sessions_dir.iterdir()):
        if not sd.is_dir():
            continue
        ctrls = _load_jsonl(sd / "controls.jsonl")
        evs = _load_jsonl(sd / "input_events.jsonl")
        if not ctrls and not evs:
            continue
        n_sessions += 1
        for c in ctrls:  # 连续值：每通道值域/波动
            for k, v in (c.get("controls") or {}).items():
                if isinstance(v, (int, float)):
                    chan_vals[k].append(float(v))
        for e in evs:  # 变化事件
            t = e.get("t_ms")
            if "tool" in e:
                _add(tool_stat[e["tool"]], t, e.get("value"))
            if "dataref" in e:
                _add(dref_stat[e["dataref"]], t, e.get("new", e.get("value")))

    def fmt(s: dict) -> str:
        vr = f"{s['vmin']:.2f}~{s['vmax']:.2f}" if s["vmin"] is not None else "-"
        return f"变化 {s['n']:>5} 次   值域 {vr}"

    print(f"扫描会话数: {n_sessions}   (目录 {sessions_dir})\n")

    print("== ① 控制通道连续值域（controls.jsonl，看是否被实际操作过；波动≈0=基本没碰）==")
    for k, vals in sorted(chan_vals.items()):
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        spread = hi - lo
        flag = "  ← 基本未操作" if spread < 1e-3 else ""
        print(f"  {k:18s} min={lo:+.3f} max={hi:+.3f}  幅度={spread:.3f}{flag}")

    print("\n== ② 控制通道变化事件（tool 键）==")
    if tool_stat:
        for k, s in sorted(tool_stat.items(), key=lambda x: -x[1]["n"]):
            print(f"  {k:18s} {fmt(s)}")
    else:
        print("  （无）")

    print("\n== ③ 状态/系统 dataref 变化（dataref 键；含全集候选扫描项）==")
    if dref_stat:
        for k, s in sorted(dref_stat.items(), key=lambda x: -x[1]["n"]):
            print(f"  {k:55s} {fmt(s)}")
    else:
        print("  （无）")

    out = {
        "sessions": n_sessions,
        "channels_range": {k: {"min": min(v), "max": max(v)} for k, v in chan_vals.items() if v},
        "tools": dict(tool_stat),
        "datarefs": dict(dref_stat),
    }
    (DC / "used_controls.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[written] {DC / 'used_controls.json'}")
    print("\n收敛最终动作集 = control_catalog.md 全集 ∩ 上面'实际变化/被操作'的项；"
          "从未出现或幅度≈0 的可删除。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
