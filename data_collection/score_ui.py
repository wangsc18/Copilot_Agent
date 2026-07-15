"""可视化打分 / 数据回看界面（Tkinter）。

打开一个会话文件夹（<X-Plane>/CoPilotDataCollector/sessions/<id>/），读取并展示
全部记录数据：
  - states.jsonl       飞行状态（高度/空速曲线）
  - controls.jsonl     真人操纵输入（8 个 xpc 控制通道曲线：油门/俯仰/横滚/舵/襟翼/起落架/减速板/停留刹）
  - input_events.jsonl 动作变化事件（时间线上的标记）
  - instructor_marks.jsonl 标注事件区间
  - scores.json        事后打分（可读写）

界面：时间线（事件区间 + 动作标记 + 游标）+ 高度/空速曲线 + 操纵输入曲线 +
逐事件打分（1-5）+ 备注。保存到 <session>/scores.json。

用法:
  python data_collection/score_ui.py                       # 弹窗选择会话文件夹
  python data_collection/score_ui.py <session文件夹路径>    # 直接打开

scores.json 会被 data_collection/segment_events.py 自动合并进 events（供蒸馏）。
"""
from __future__ import annotations

import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# 飞行状态 dataref 候选键
ALT = ["sim/cockpit2/gauges/indicators/altitude_ft_pilot", "sim/flightmodel/position/elevation"]
IAS = ["sim/cockpit2/gauges/indicators/airspeed_kts_pilot"]
VSI = ["sim/cockpit2/gauges/indicators/vvi_fpm_pilot"]
GS = ["sim/cockpit2/gauges/indicators/ground_speed_kt"]
HDG = ["sim/cockpit2/gauges/indicators/heading_AHARS_deg_mag_pilot", "sim/flightmodel/position/psi"]
PITCH = ["sim/flightmodel/position/theta"]
ROLL = ["sim/flightmodel/position/phi"]
GEAR = ["sim/flightmodel2/gear/gear_deploy_ratio"]
FLAPS = ["sim/flightmodel2/controls/flap_ratio_deployed"]
THR = ["sim/flightmodel2/engines/throttle_used_ratio[0]"]

# 操纵通道（xpc 动作空间）
ANALOG_CONTROLS = ["set_throttle", "set_pitch_cmd", "set_roll_cmd", "set_rudder_cmd"]
ANALOG_COLORS = {
    "set_throttle": "#38bdf8",
    "set_pitch_cmd": "#f87171",
    "set_roll_cmd": "#4ade80",
    "set_rudder_cmd": "#fbbf24",
}
ANALOG_LABEL = {"set_throttle": "THR", "set_pitch_cmd": "PIT", "set_roll_cmd": "ROL", "set_rudder_cmd": "RUD"}
ANALOG_LABEL_ZH = {"set_throttle": "油门", "set_pitch_cmd": "俯仰", "set_roll_cmd": "横滚", "set_rudder_cmd": "方向舵"}
DISCRETE_CONTROLS = ["set_gear", "set_flaps", "set_speedbrake", "parkbrake"]
DISCRETE_MAX = {"set_gear": 1.0, "set_flaps": 1.0, "set_speedbrake": 1.5, "parkbrake": 1.0}
DISCRETE_LABEL = {"set_gear": "GEAR", "set_flaps": "FLAP", "set_speedbrake": "SPDBRK", "parkbrake": "PRK"}
DISCRETE_LABEL_ZH = {"set_gear": "起落架", "set_flaps": "襟翼", "set_speedbrake": "减速板", "parkbrake": "停留刹"}
FLIGHT_ZH = {"ALT": "高度", "IAS": "空速", "GS": "地速", "VSI": "升降", "HDG": "航向", "PIT": "俯仰", "ROL": "滚转"}

EVENT_COLORS = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6", "#a855f7", "#ec4899", "#14b8a6", "#84cc16"]


def _get(d: dict, keys: list[str]) -> float | None:
    for k in keys:
        if k in d:
            v = d[k]
            if isinstance(v, list):
                v = v[0] if v else None
            if v is None:
                continue
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def _load_jsonl(path: Path) -> list[dict]:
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


def _build_events(marks: list[dict]) -> list[dict]:
    events: list[dict] = []
    cur = None
    for m in marks:
        kind = m.get("kind")
        t = int(m.get("t_ms", 0))
        if kind == "event_start":
            cur = {"name": m.get("event_name") or "unnamed", "t0": t, "t1": t,
                   "plugin_score": m.get("score"), "score": None, "comment": ""}
        elif kind == "event_end" and cur is not None:
            cur["t1"] = t
            if m.get("score") is not None:
                cur["plugin_score"] = m.get("score")
            events.append(cur)
            cur = None
    if cur is not None:
        events.append(cur)
    return events


class ScoringApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Co-Pilot 打分 / 数据回看")
        root.geometry("1200x860")

        self.session_dir: Path | None = None
        self.states: list[dict] = []
        self.times: list[int] = []
        self.controls: list[dict] = []       # controls.jsonl 原始记录
        self.ctrl_times: list[int] = []
        self.input_events: list[dict] = []   # input_events.jsonl
        self.events: list[dict] = []
        self.scores: dict[str, dict] = {}
        self.t0 = 0
        self.t1 = 1
        self.play_job = None
        self.play_speed = 5.0
        self._redraw_job = None

        self._apply_theme()
        self._build_ui()

    # ---------------- theme ----------------
    def _apply_theme(self) -> None:
        import tkinter.font as tkfont
        self.font_ui = ("Microsoft YaHei UI", 10)
        self.font_leg = tkfont.Font(family="Microsoft YaHei UI", size=8)
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except Exception:
            pass
        BG, BG2, FG, DIM, ACC = "#0f172a", "#1e293b", "#e2e8f0", "#94a3b8", "#2563eb"
        self.root.configure(bg=BG)
        s.configure(".", background=BG, foreground=FG, font=self.font_ui, borderwidth=0, focusthickness=0)
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("TLabelframe", background=BG, foreground=DIM, borderwidth=1)
        s.configure("TLabelframe.Label", background=BG, foreground=DIM)
        s.configure("TButton", background=BG2, foreground=FG, borderwidth=0, padding=(12, 6))
        s.map("TButton", background=[("active", "#334155"), ("pressed", "#334155")])
        s.configure("Accent.TButton", background=ACC, foreground="#ffffff", padding=(12, 6))
        s.map("Accent.TButton", background=[("active", "#1d4ed8")])
        s.configure("TEntry", fieldbackground=BG2, foreground=FG, bordercolor=BG2,
                    lightcolor=BG2, darkcolor=BG2, insertcolor=FG, padding=4)
        s.configure("TCombobox", fieldbackground=BG2, foreground=FG, background=BG2,
                    bordercolor=BG2, lightcolor=BG2, darkcolor=BG2, arrowcolor=FG, padding=4)
        s.map("TCombobox", fieldbackground=[("readonly", BG2)], foreground=[("readonly", FG)],
              background=[("readonly", BG2)])
        s.configure("Horizontal.TScale", background=BG, troughcolor=BG2)

    def _draw_legend(self, c, x, y, items) -> None:
        for color, text in items:
            c.create_rectangle(x, y, x + 12, y + 10, fill=color, outline="")
            c.create_text(x + 16, y + 5, anchor=tk.W, text=text, fill="#cbd5e1", font=self.font_leg)
            x += 18 + self.font_leg.measure(text) + 12

    # ---------------- UI ----------------
    def _build_ui(self) -> None:
        bar = ttk.Frame(self.root)
        bar.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(bar, text="打开会话文件夹", command=self.open_dialog).pack(side=tk.LEFT)
        ttk.Button(bar, text="播放/暂停", command=self.toggle_play).pack(side=tk.LEFT, padx=4)
        ttk.Label(bar, text="倍速:").pack(side=tk.LEFT, padx=(8, 2))
        self.speed_var = tk.StringVar(value="5x")
        ttk.Combobox(bar, textvariable=self.speed_var, values=["1x", "2x", "5x", "10x", "20x"],
                     width=5, state="readonly").pack(side=tk.LEFT)
        ttk.Button(bar, text="保存全部打分", command=self.save_all, style="Accent.TButton").pack(side=tk.RIGHT)
        self.summary_var = tk.StringVar(value="未打开会话")
        ttk.Label(bar, textvariable=self.summary_var).pack(side=tk.RIGHT, padx=12)

        body = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        left = ttk.Frame(body, width=330)
        body.add(left, weight=0)
        ttk.Label(left, text="事件（点击定位）").pack(anchor=tk.W)
        self.event_list = tk.Listbox(left, height=34, activestyle="dotbox",
            bg="#1e293b", fg="#e2e8f0", selectbackground="#2563eb", selectforeground="#ffffff",
            borderwidth=0, highlightthickness=0, font=("Microsoft YaHei UI", 10))
        self.event_list.pack(fill=tk.BOTH, expand=True)
        self.event_list.bind("<<ListboxSelect>>", self._on_event_select)

        right = ttk.Frame(body)
        body.add(right, weight=1)

        ttk.Label(right, text="时间线（事件区间 + 动作标记 + 游标）").pack(anchor=tk.W, pady=(4, 0))
        self.tl_canvas = tk.Canvas(right, height=96, bg="#0f172a", highlightthickness=1)
        self.tl_canvas.pack(fill=tk.X)
        self.tl_canvas.bind("<Button-1>", self._on_canvas_click)
        self.tl_canvas.bind("<B1-Motion>", self._on_canvas_click)

        ttk.Label(right, text="高度(ft) / 空速(kt)").pack(anchor=tk.W, pady=(6, 0))
        self.flight_canvas = tk.Canvas(right, height=170, bg="#0b1220", highlightthickness=1)
        self.flight_canvas.pack(fill=tk.X)

        ttk.Label(right, text="操纵输入（油门/俯仰/横滚/舵 -1..1，下栏为起落架/襟翼/减速板/停留刹）").pack(anchor=tk.W, pady=(6, 0))
        self.ctrl_canvas = tk.Canvas(right, height=190, bg="#0b1220", highlightthickness=1)
        self.ctrl_canvas.pack(fill=tk.X)

        self.slider = ttk.Scale(right, from_=0, to=1, orient=tk.HORIZONTAL, command=self._on_slider)
        self.slider.pack(fill=tk.X, pady=4)

        self.readout_var = tk.StringVar(value="游标位置：—")
        ttk.Label(right, textvariable=self.readout_var, font=("Microsoft YaHei UI", 10), justify=tk.LEFT).pack(anchor=tk.W)

        sf = ttk.LabelFrame(right, text="当前事件打分")
        sf.pack(fill=tk.X, pady=6)
        self.sel_event_var = tk.StringVar(value="未选择事件")
        ttk.Label(sf, textvariable=self.sel_event_var).pack(anchor=tk.W, padx=6, pady=4)
        row = ttk.Frame(sf)
        row.pack(fill=tk.X, padx=6)
        ttk.Label(row, text="打分 1-5:").pack(side=tk.LEFT)
        self.score_var = tk.StringVar(value="3")
        ttk.Combobox(row, textvariable=self.score_var, values=["1", "2", "3", "4", "5"],
                     width=4, state="readonly").pack(side=tk.LEFT, padx=6)
        for v in range(1, 6):
            ttk.Button(row, text=str(v), width=2,
                       command=lambda v=v: self.score_var.set(str(v))).pack(side=tk.LEFT, padx=1)
        crow = ttk.Frame(sf)
        crow.pack(fill=tk.X, padx=6, pady=4)
        ttk.Label(crow, text="备注:").pack(side=tk.LEFT)
        self.comment_var = tk.StringVar()
        ttk.Entry(crow, textvariable=self.comment_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(sf, text="保存该事件打分", command=self.save_current, style="Accent.TButton").pack(anchor=tk.W, padx=6, pady=4)

        self.status_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.status_var, foreground="#94a3b8").pack(anchor=tk.W, padx=8)
        self.root.bind("<Configure>", self._schedule_redraw)

    # ---------------- load ----------------
    def open_dialog(self) -> None:
        d = filedialog.askdirectory(title="选择会话文件夹（含 states.jsonl / controls.jsonl）")
        if d:
            self.open_session(Path(d))

    def open_session(self, d: Path) -> None:
        if not (d / "states.jsonl").exists() and not (d / "instructor_marks.jsonl").exists():
            messagebox.showerror("无法打开", f"该文件夹没有 states.jsonl / instructor_marks.jsonl：\n{d}")
            return
        self.session_dir = d
        self.states = _load_jsonl(d / "states.jsonl")
        self.times = [int(s.get("t_ms", 0)) for s in self.states]
        self.controls = _load_jsonl(d / "controls.jsonl")
        self.ctrl_times = [int(c.get("t_ms", 0)) for c in self.controls]
        self.input_events = _load_jsonl(d / "input_events.jsonl")
        marks = _load_jsonl(d / "instructor_marks.jsonl")
        self.events = _build_events(marks)
        self._load_scores(d / "scores.json")
        times_all = self.times + self.ctrl_times + [int(m.get("t_ms", 0)) for m in marks]
        if times_all:
            self.t0, self.t1 = min(times_all), max(times_all)
        else:
            self.t0, self.t1 = 0, 1
        if self.t1 <= self.t0:
            self.t1 = self.t0 + 1

        for e in self.events:
            key = self._ekey(e)
            sc = self.scores.get(key)
            if sc:
                e["score"] = sc.get("score")
                e["comment"] = sc.get("comment", "")

        self.slider.configure(from_=self.t0, to=self.t1)
        self.slider.set(self.t0)

        dur = (self.t1 - self.t0) / 1000.0
        self.summary_var.set(
            f"{d.name} | 状态 {len(self.states)} | 操纵 {len(self.controls)} | "
            f"动作 {len(self.input_events)} | 事件 {len(self.events)} | 时长 {dur:.0f}s"
        )
        self._refresh_event_list()
        self._schedule_redraw()
        self._set_status(f"已加载 {d.name}")

    def _load_scores(self, path: Path) -> None:
        self.scores = {}
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        for item in data if isinstance(data, list) else data.values():
            key = self._ekey({"name": item.get("event_name", ""), "t0": int(item.get("t_start_ms", 0))})
            self.scores[key] = item

    # ---------------- drawing ----------------
    def _x_of(self, t: float, canvas_w: float, margin: float = 8.0) -> float:
        return margin + (t - self.t0) / (self.t1 - self.t0) * (canvas_w - 2 * margin)

    def _draw_all(self) -> None:
        self._draw_timeline()
        self._draw_flight_plot()
        self._draw_control_plot()

    def _schedule_redraw(self, *_) -> None:
        # 窗口首次布局/调整尺寸后重画（首次 _draw_all 时画布宽≈1，曲线会被挤到边缘）
        if self._redraw_job:
            self.root.after_cancel(self._redraw_job)
        self._redraw_job = self.root.after(30, self._draw_all)

    def _draw_timeline(self) -> None:
        c = self.tl_canvas
        c.delete("all")
        w = c.winfo_width() or 1100
        c.create_line(8, 56, w - 8, 56, fill="#334155")
        # 动作标记（input_events）：淡色细线
        for ev in self.input_events:
            t = int(ev.get("t_ms", 0))
            if t < self.t0 or t > self.t1:
                continue
            x = self._x_of(t, w)
            is_tool = "tool" in ev
            color = "#1e3a5f" if is_tool else "#3a2a1e"
            c.create_line(x, 44, x, 68, fill=color)
        # 事件区间
        for i, e in enumerate(self.events):
            x0 = self._x_of(e["t0"], w)
            x1 = self._x_of(e["t1"], w)
            if x1 - x0 < 3:
                x1 = x0 + 3
            color = EVENT_COLORS[i % len(EVENT_COLORS)]
            c.create_rectangle(x0, 24, x1, 56, fill=color, outline="")
            label = e["name"]
            if len(label) > 18:
                label = label[:17] + "…"
            c.create_text(x0 + 3, 16, anchor=tk.NW, text=label, fill=color, font=("Segoe UI", 8))
            if e.get("score") is not None:
                c.create_text((x0 + x1) / 2, 40, text=str(int(e["score"])), fill="white",
                              font=("Segoe UI", 9, "bold"))
        ph = self._x_of(float(self.slider.get()), w)
        c.create_line(ph, 8, ph, 72, fill="#f8fafc", width=2)
        c.create_text(8, 80, anchor=tk.NW,
                      text=f"t={float(self.slider.get()):.0f}", fill="#cbd5e1", font=("Consolas", 8))

    def _draw_flight_plot(self) -> None:
        c = self.flight_canvas
        c.delete("all")
        w = c.winfo_width() or 1100
        h = c.winfo_height() or 170
        top, bottom = 12.0, h - 22.0
        for gy in range(1, 4):
            yy = top + gy * (bottom - top) / 4
            c.create_line(8, yy, w - 8, yy, fill="#162032", width=1)
        for i, e in enumerate(self.events):
            x0 = self._x_of(e["t0"], w)
            x1 = self._x_of(e["t1"], w)
            c.create_rectangle(x0, top, x1, bottom, fill=EVENT_COLORS[i % len(EVENT_COLORS)], stipple="gray12", outline="")
        if len(self.states) < 2:
            c.create_text(w / 2, h / 2, text="无飞行状态数据", fill="#64748b")
            return
        idxs = list(range(0, len(self.states), max(1, len(self.states) // 800)))
        alts = [(_get(self.states[i].get("datarefs", {}), ALT), i) for i in idxs]
        iass = [(_get(self.states[i].get("datarefs", {}), IAS), i) for i in idxs]
        aval = [a for a, _ in alts if a is not None]
        ival = [a for a, _ in iass if a is not None]
        amin, amax = (min(aval), max(aval)) if aval else (0, 1)
        imin, imax = (min(ival), max(ival)) if ival else (0, 1)
        if amax <= amin: amax = amin + 1
        if imax <= imin: imax = imin + 1

        def y(v, lo, hi):
            return bottom - (v - lo) / (hi - lo) * (bottom - top)

        def line(samples, lo, hi, color):
            pts = []
            for v, i in samples:
                if v is None:
                    continue
                pts.append(self._x_of(self.times[i], w))
                pts.append(y(v, lo, hi))
            if len(pts) >= 4:
                c.create_line(pts, fill=color, width=3)

        line(alts, amin, amax, "#38bdf8")
        line(iass, imin, imax, "#fbbf24")
        ph = self._x_of(float(self.slider.get()), w)
        c.create_line(ph, top, ph, bottom, fill="#f8fafc", width=2)
        self._draw_legend(c, 8, 4, [("#38bdf8", "高度 ALT"), ("#fbbf24", "空速 IAS")])
        c.create_text(w - 8, 8, anchor=tk.NE,
                      text=f"{amin:.0f}-{amax:.0f}ft   {imin:.0f}-{imax:.0f}kt",
                      fill="#64748b", font=self.font_leg)

    def _draw_control_plot(self) -> None:
        c = self.ctrl_canvas
        c.delete("all")
        w = c.winfo_width() or 1100
        h = c.winfo_height() or 190
        a_top, a_bottom = 10.0, 110.0          # 模拟量区
        disc_top = 124.0                        # 离散量区起点
        for gy in range(1, 4):
            yy = a_top + gy * (a_bottom - a_top) / 4
            c.create_line(8, yy, w - 8, yy, fill="#162032", width=1)
        row_h = (h - disc_top - 6) / len(DISCRETE_CONTROLS)

        # 事件阴影
        for i, e in enumerate(self.events):
            x0 = self._x_of(e["t0"], w)
            x1 = self._x_of(e["t1"], w)
            c.create_rectangle(x0, a_top, x1, a_bottom, fill=EVENT_COLORS[i % len(EVENT_COLORS)], stipple="gray12", outline="")

        # 中线 0
        mid = (a_top + a_bottom) / 2
        c.create_line(8, mid, w - 8, mid, fill="#1e293b")

        if len(self.controls) < 2:
            c.create_text(w / 2, h / 2, text="无操纵数据 controls.jsonl", fill="#64748b")
            return

        idxs = list(range(0, len(self.controls), max(1, len(self.controls) // 1000)))

        def ya(v: float) -> float:
            v = max(-1.0, min(1.0, v))
            return mid - v * ((a_bottom - a_top) / 2)

        # 模拟量曲线
        for ch in ANALOG_CONTROLS:
            pts = []
            for i in idxs:
                cd = self.controls[i].get("controls", {})
                v = cd.get(ch)
                if v is None:
                    continue
                pts.append(self._x_of(self.ctrl_times[i], w))
                pts.append(ya(float(v)))
            if len(pts) >= 4:
                c.create_line(pts, fill=ANALOG_COLORS[ch], width=3)

        # 离散量：每通道一行阶梯填充
        for ri, ch in enumerate(DISCRETE_CONTROLS):
            ry0 = disc_top + ri * row_h
            ry1 = ry0 + row_h - 2
            c.create_text(w - 8, (ry0 + ry1) / 2, anchor=tk.E, text=DISCRETE_LABEL_ZH[ch],
                          fill="#94a3b8", font=("Microsoft YaHei UI", 8))
            mx = DISCRETE_MAX[ch]
            pts = []
            for i in idxs:
                cd = self.controls[i].get("controls", {})
                v = cd.get(ch)
                if v is None:
                    continue
                vv = max(0.0, min(mx, float(v)))
                yy = ry1 - (vv / mx) * (ry1 - ry0)
                pts.append(self._x_of(self.ctrl_times[i], w))
                pts.append(yy)
            if len(pts) >= 4:
                c.create_line(pts, fill="#22d3ee", width=2)

        ph = self._x_of(float(self.slider.get()), w)
        c.create_line(ph, a_top, ph, h - 4, fill="#f8fafc", width=2)
        self._draw_legend(c, 8, 2, [(ANALOG_COLORS[k], f"{ANALOG_LABEL_ZH[k]} {ANALOG_LABEL[k]}")
                                    for k in ANALOG_CONTROLS])

    # ---------------- interaction ----------------
    def _on_slider(self, _val: str) -> None:
        self._draw_all()
        self._update_readout()

    def _on_canvas_click(self, ev) -> None:
        w = self.tl_canvas.winfo_width() or 1100
        margin = 8.0
        frac = max(0.0, min(1.0, (ev.x - margin) / max(1.0, (w - 2 * margin))))
        t = self.t0 + frac * (self.t1 - self.t0)
        self.slider.set(t)
        self._draw_all()
        self._update_readout()

    def _nearest(self, times: list[int], t: float) -> int | None:
        if not times:
            return None
        lo, hi = 0, len(times) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if times[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _update_readout(self) -> None:
        t = float(self.slider.get())
        # 飞行状态
        si = self._nearest(self.times, t) if self.times else None
        sd = self.states[si].get("datarefs", {}) if si is not None else {}
        g = lambda keys: _get(sd, keys)  # noqa: E731
        def fmt(v):
            return f"{v:.0f}" if v is not None else "-"
        flight = " · ".join(f"{FLIGHT_ZH[k]} {fmt(v)}" for k, v in (
            ("ALT", g(ALT)), ("IAS", g(IAS)), ("GS", g(GS)), ("VSI", g(VSI)),
            ("HDG", g(HDG)), ("PIT", g(PITCH)), ("ROL", g(ROLL))))
        # 操纵输入
        ci = self._nearest(self.ctrl_times, t) if self.ctrl_times else None
        cd = self.controls[ci].get("controls", {}) if ci is not None else {}
        def cf(v):
            return f"{v:.2f}" if isinstance(v, (int, float)) else "-"
        ctrl = " · ".join(f"{ANALOG_LABEL_ZH[k]} {cf(cd.get(k))}" for k in ANALOG_CONTROLS)
        disc = " · ".join(f"{DISCRETE_LABEL_ZH[k]} {cf(cd.get(k))}" for k in DISCRETE_CONTROLS)
        ttag = self.times[si] if si is not None else self.ctrl_times[ci] if ci is not None else int(t)
        self.readout_var.set(f"时间 {ttag} ms\n飞行  {flight}\n操纵  {ctrl}  |  {disc}")

    def _on_event_select(self, _ev) -> None:
        sel = self.event_list.curselection()
        if not sel:
            return
        e = self.events[sel[0]]
        mid = (e["t0"] + e["t1"]) / 2
        self.slider.set(mid)
        self.sel_event_var.set(
            f"事件：{e['name']}   区间 {e['t0']}–{e['t1']}ms ({(e['t1']-e['t0'])/1000:.1f}s)")
        self.score_var.set(str(e.get("score") if e.get("score") is not None else 3))
        self.comment_var.set(e.get("comment", "") or "")
        self._draw_all()
        self._update_readout()

    def _refresh_event_list(self) -> None:
        self.event_list.delete(0, tk.END)
        for i, e in enumerate(self.events):
            sc = e.get("score")
            sctext = f"  [分:{int(sc)}]" if sc is not None else ""
            dur = (e["t1"] - e["t0"]) / 1000.0
            self.event_list.insert(
                tk.END, f"{i+1}. {e['name']}{sctext}  ({e['t0']}–{e['t1']}ms, {dur:.1f}s)")

    # ---------------- scoring ----------------
    @staticmethod
    def _ekey(e: dict) -> str:
        return f"{e.get('name', '')}@{int(e.get('t0', 0))}"

    def save_current(self) -> None:
        sel = self.event_list.curselection()
        if not sel:
            messagebox.showinfo("提示", "先在左侧选择一个事件")
            return
        e = self.events[sel[0]]
        try:
            score = int(self.score_var.get())
        except ValueError:
            score = None
        if score is not None and not (1 <= score <= 5):
            messagebox.showwarning("打分范围", "打分需 1-5")
            return
        e["score"] = score
        e["comment"] = self.comment_var.get().strip()
        self.scores[self._ekey(e)] = {
            "event_name": e["name"], "t_start_ms": int(e["t0"]), "t_end_ms": int(e["t1"]),
            "score": score, "comment": e["comment"],
        }
        self._persist_scores()
        self._refresh_event_list()
        self._draw_timeline()
        self._set_status(f"已保存：{e['name']} → {score}")

    def save_all(self) -> None:
        self._persist_scores()
        messagebox.showinfo("已保存", f"打分写入 {self.session_dir}/scores.json")

    def _persist_scores(self) -> None:
        if self.session_dir is None:
            return
        data = sorted(self.scores.values(), key=lambda x: int(x.get("t_start_ms", 0)))
        (self.session_dir / "scores.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- playback ----------------
    def toggle_play(self) -> None:
        if self.play_job:
            self.root.after_cancel(self.play_job)
            self.play_job = None
            self._set_status("已暂停")
            return
        try:
            self.play_speed = float(self.speed_var.get().rstrip("x"))
        except ValueError:
            self.play_speed = 5.0
        self._step_play()

    def _step_play(self) -> None:
        t = float(self.slider.get())
        t += int(self.play_speed * 1000 * 0.1)
        if t >= self.t1:
            self.slider.set(self.t1)
            self._draw_all()
            self._update_readout()
            self.play_job = None
            self._set_status("播放结束")
            return
        self.slider.set(t)
        self._draw_all()
        self._update_readout()
        self.play_job = self.root.after(100, self._step_play)

    def _set_status(self, s: str) -> None:
        self.status_var.set(s)


def main(argv: list[str]) -> int:
    root = tk.Tk()
    app = ScoringApp(root)
    if len(argv) > 1:
        app.open_session(Path(argv[1]))
    else:
        app.open_dialog()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
