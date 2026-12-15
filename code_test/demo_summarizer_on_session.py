"""在真实采集的 states.jsonl 上演示 StateSummarizer（滑动窗口 + 突变检测）。

用法：
  python code_test/demo_summarizer_on_session.py "<states.jsonl 路径>"
  python code_test/demo_summarizer_on_session.py            # 用默认示例路径

把 C++ 插件记录的 {"t_ms","datarefs":{...}} 逐条转成 FlightSnapshot；若同目录有
controls.jsonl，则把油门/襟翼/起落架按最近时间戳合并进来（否则 thr 恒为 0）。
然后以 10s 滑动窗口扫过整段，每隔几秒打印一次摘要，并列出整段被标为"突变"的时刻。
"""
import bisect
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_core import FlightSnapshot
from agent_core.state_summarizer import summarize

DEFAULT = r"E:\SteamLibrary\steamapps\common\X-Plane 11\CoPilotDataCollector\sessions\20260715-124136\states.jsonl"


def _get(d: dict, keys: list[str]) -> float | None:
    for k in keys:
        if k in d:
            v = d[k]
            if isinstance(v, list):
                v = sum(v) / len(v) if v else 0.0
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def _load_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _build_throttle_lookup(ctrl_records: list[dict]):
    """controls.jsonl → (排序的 t_ms 列表, {t_ms: controls_dict})，用于按最近时间取油门/襟翼/起落架。"""
    pairs = []
    for r in ctrl_records:
        t = int(r.get("t_ms", 0))
        c = r.get("controls") or {}
        pairs.append((t, c))
    pairs.sort(key=lambda x: x[0])
    times = [p[0] for p in pairs]
    return times, pairs


def _nearest_ctrl(times: list[int], pairs, t_ms: int, key: str) -> float | None:
    if not times:
        return None
    i = bisect.bisect_left(times, t_ms)
    if i == 0:
        c = pairs[0][1]
    elif i >= len(times):
        c = pairs[-1][1]
    else:
        # 取更近的那一个
        c = pairs[i][1] if abs(times[i] - t_ms) <= abs(times[i - 1] - t_ms) else pairs[i - 1][1]
    v = c.get(key)
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def to_snapshot(rec: dict, times, pairs) -> FlightSnapshot:
    d = rec.get("datarefs") or {}
    t_ms = int(rec.get("t_ms", 0))
    alt_ft = _get(d, ["sim/cockpit2/gauges/indicators/altitude_ft_pilot"])
    if alt_ft is None:
        elev_m = _get(d, ["sim/flightmodel/position/elevation"])
        alt_ft = elev_m * 3.28084 if elev_m is not None else 0.0
    # 油门/襟翼/起落架优先从 controls.jsonl 取（最近时间戳），其次从 states 取
    thr = _nearest_ctrl(times, pairs, t_ms, "set_throttle")
    if thr is None:
        thr = _get(d, ["sim/flightmodel2/engines/throttle_used_ratio[0]"]) or 0.0
    flaps = _nearest_ctrl(times, pairs, t_ms, "set_flaps")
    if flaps is None:
        flaps = _get(d, ["sim/flightmodel2/controls/flap_ratio_deployed"]) or 0.0
    gear = _nearest_ctrl(times, pairs, t_ms, "set_gear")
    if gear is None:
        gear = _get(d, ["sim/flightmodel2/gear/gear_deploy_ratio"]) or 0.0
    return FlightSnapshot(
        timestamp_s=t_ms / 1000.0,
        altitude_ft=float(alt_ft or 0.0),
        altitude_msl_m=float(alt_ft or 0.0) * 0.3048,
        airspeed_kts=_get(d, ["sim/cockpit2/gauges/indicators/airspeed_kts_pilot"]) or 0.0,
        ground_speed_kts=_get(d, ["sim/cockpit2/gauges/indicators/ground_speed_kt"]) or 0.0,
        vertical_speed_fpm=_get(d, ["sim/cockpit2/gauges/indicators/vvi_fpm_pilot"]) or 0.0,
        pitch_deg=_get(d, ["sim/flightmodel/position/theta"]) or 0.0,
        roll_deg=_get(d, ["sim/flightmodel/position/phi"]) or 0.0,
        heading_true_deg=_get(d, ["sim/flightmodel/position/psi",
                                  "sim/cockpit2/gauges/indicators/heading_AHARS_deg_mag_pilot"]) or 0.0,
        gear_ratio=float(gear),
        throttle_cmd=float(thr),
        throttle_used_ratio=float(thr),
        flaps_ratio=float(flaps),
        speedbrake_ratio=0.0, park_brake_ratio=0.0, left_brake_ratio=0.0, right_brake_ratio=0.0,
    )


def main() -> int:
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(DEFAULT)
    if not path.exists():
        print(f"[err] 找不到文件: {path}")
        return 1
    state_recs = _load_jsonl(path)
    if not state_recs:
        print(f"[err] {path} 没有有效记录")
        return 1
    ctrl_recs = _load_jsonl(path.parent / "controls.jsonl")
    times, pairs = _build_throttle_lookup(ctrl_recs)

    snaps = [to_snapshot(r, times, pairs) for r in state_recs]
    snaps = [s for s in snaps if s is not None]
    snaps.sort(key=lambda s: s.timestamp_s)
    if len(snaps) < 2:
        print("[err] 有效样本不足 2 条")
        return 1

    t0, t1 = snaps[0].timestamp_s, snaps[-1].timestamp_s
    alt_lo = min(s.altitude_ft for s in snaps)
    alt_hi = max(s.altitude_ft for s in snaps)
    ias_hi = max(s.airspeed_kts for s in snaps)
    print(f"已加载 {len(snaps)} 条状态"
          + (f" + {len(ctrl_recs)} 条 controls（已合并油门/襟翼/起落架）" if ctrl_recs else "（未找到 controls.jsonl，thr=0）"))
    print(f"时长 {t1 - t0:.1f}s | 高度 {alt_lo:.0f}→{alt_hi:.0f}ft | 最大空速 {ias_hi:.0f}kt\n")

    win, step = 10.0, 5.0
    print("=" * 74)
    print(f" 滑动窗口摘要（窗口 {win:.0f}s，步长 {step:.0f}s）")
    print("=" * 74)
    all_jumps = []
    t = t0 + win
    while t <= t1 + 0.1:
        w = [s for s in snaps if t - win <= s.timestamp_s <= t]
        if len(w) >= 2:
            summ = summarize(w, window_s=win)
            tok = summ.token.replace("\n", "  |  ")
            print(f"[t={t - t0:6.1f}s] {tok}")
            all_jumps.extend((round(t - t0, 1), j) for j in summ.jumps)
        t += step

    print("\n" + "=" * 74)
    print(" 整段被标为'突变'的时刻（按时间去重）")
    print("=" * 74)
    seen = set()
    uniq = []
    for at, j in all_jumps:
        key = (j.signal, at)
        if key not in seen:
            seen.add(key)
            uniq.append((at, j))
    if uniq:
        for at, j in uniq:
            print(f"  t={at:7.1f}s   {j.signal:<22} Δ={j.delta:+.1f}")
    else:
        print("  （整段未检测到超阈值的突变）")
    print(f"\n（突变阈值见 state_summarizer.JUMP_THRESHOLDS；抬轮/收起落架/加油门这类剧烈变化会被标出，属正常）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
