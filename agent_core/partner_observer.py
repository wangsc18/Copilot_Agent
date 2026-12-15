"""Read-only online evaluation of the partner interpreter. Never dispatches commands."""
from __future__ import annotations

import json
import os
import threading
import time

from openai import OpenAI

from agent_core.copilot_state_monitor import XPlaneStateReader as Reader
from data_collection.joint_observation import ControlHistory, ObservationConfig
from data_collection.prepare_partner_understanding import BuildConfig, StateHistory, make_observation
from training.state_understanding import reasoning_protocol as protocol


WINDOW = BuildConfig()
TASKS = ("situation_understanding", "behavior_understanding")
TIMEOUT_S = 12
STATE_CHANNELS = [
    {"index": i, "name": name, "selected_source": source} for i, (name, source) in enumerate((
        ("altitude_ft", Reader.DREF_ALTITUDE), ("airspeed_kts", Reader.DREF_AIRSPEED),
        ("pitch_deg", "sim/flightmodel/position/theta"), ("roll_deg", "sim/flightmodel/position/phi"),
        ("sim_paused", "sim/time/paused"), ("sim_in_replay", "sim/time/is_in_replay"),
        ("sim_running_time_s", "sim/time/total_running_time_sec"), ("sim_speed_actual", "sim/time/sim_speed_actual"),
    ))
]
CONTROL_CHANNELS = [
    {"index": 0, "name": "roll_input", "kind": "continuous", "selected_source": Reader.DREF_PARTNER_ROLL,
     "raw": {"min": -1, "max": 1}},
    {"index": 1, "name": "throttle_1", "kind": "continuous",
     "selected_source": "sim/cockpit2/engine/actuators/throttle_ratio", "raw": {"min": 0, "max": 1}},
]


def build_context(samples):
    if len(samples) < 2:
        return None, "waiting_for_samples"
    state_rows, control_rows = [], []
    origin = samples[0].snapshot.timestamp_s
    for sample in samples:
        s = sample.snapshot
        elapsed = round((s.timestamp_s - origin) * 1e6)
        engine = (s.aircraft_systems or {}).get("engines", {}).get("throttle_ratio") or []
        state_rows.append({"elapsed_us": elapsed, "x": [
            sample.altitude_ft, sample.airspeed_kts, s.pitch_deg, s.roll_deg,
            s.sim_paused, s.sim_in_replay, s.sim_running_time_s, s.sim_speed_actual,
        ]})
        control_rows.append({"elapsed_us": elapsed, "u": [sample.roll_input, engine[0] if engine else None]})
    states = StateHistory(state_rows, STATE_CHANNELS)
    controls = ControlHistory(control_rows, CONTROL_CHANNELS, ObservationConfig(
        history_s=WINDOW.history_s, maximum_control_gap_s=WINDOW.maximum_control_gap_s,
        edge_tolerance_s=WINDOW.edge_tolerance_s))
    observation, issue = make_observation(states, controls, len(samples) - 1, WINDOW)
    return (protocol.observed_context(observation["context"]), None) if observation else (None, issue)


class PartnerObserver:
    def __init__(self, read_window, log):
        self.read_window = read_window
        self.log = log
        self.stop_event = threading.Event()
        self.model = os.getenv("COPILOT_QWEN_MODEL") or "copilot-state-qa"
        self.address = os.getenv("COPILOT_QWEN_BASE_URL") or "http://127.0.0.1:18080/v1"
        self.thread = threading.Thread(target=self._run, name="qwen_observer", daemon=True)
        self._latest = None
        self._lock = threading.Lock()

    def latest_interpretation(self):
        with self._lock:
            item = self._latest
        return item if item and 0 <= time.time() - item["window_end_s"] <= WINDOW.step_s else None

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()  # Do not wait for HTTP on the Tk thread.

    def _emit(self, event, **fields):
        if not self.stop_event.is_set():
            self.log("[qwen_observer] " + json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False))

    def _probe(self, client, task):
        samples = self.read_window(WINDOW.history_s + WINDOW.maximum_state_gap_s)
        cutoff = samples[-1].snapshot.timestamp_s if samples else None
        if cutoff is None or not 0 <= time.time() - cutoff <= WINDOW.maximum_state_gap_s:
            self._emit("skipped", reason="no_fresh_snapshot", window_end_s=cutoff)
            return False
        context, issue = build_context(samples)
        if issue:
            self._emit("skipped", reason=issue, window_end_s=cutoff)
            return False
        context["question"] = protocol.QUESTIONS[task]
        row = {"prompt": [{"content": json.dumps(context, ensure_ascii=False, allow_nan=False)}]}
        evidence = {name: {k: v for k, v in signal.items() if k in (
            "start", "current", "delta", "quality", "first_change_at_s")}
            for group in ("state_evidence", "control_evidence") for name, signal in context[group]["signals"].items()}
        fields = dict(task=task, window_start_s=round(cutoff - context["state_evidence"]["coverage_s"], 4),
                      window_end_s=cutoff, evidence=evidence)
        before = time.monotonic()
        try:
            reply = client.chat.completions.create(
                model=self.model, messages=protocol.messages(row, task), temperature=0, seed=42,
                max_tokens=768, extra_body={"chat_template_kwargs": {"enable_thinking": False},
                                            "structured_outputs": {"json": protocol.response_schema(task)}})
        except Exception as exc:
            self._emit("request_error", **fields, error=type(exc).__name__, http_status=getattr(exc, "status_code", None),
                       request_s=round(time.monotonic() - before, 3), age_s=round(time.time() - cutoff, 3))
            return True
        duration, age = time.monotonic() - before, time.time() - cutoff
        choice = reply.choices[0]
        raw = choice.message.content or ""
        reference = protocol.label(context, task)
        score = protocol.score(raw, reference, task, truncated=choice.finish_reason == "length")
        if score["format_valid"]:
            with self._lock:
                self._latest = {"task": task, "window_start_s": fields["window_start_s"],
                                "window_end_s": cutoff, "model_facts": json.loads(raw)["facts"]}
        self._emit("result", **fields, request_s=round(duration, 3), age_s=round(age, 3),
                   output=json.loads(raw) if score["json_valid"] else raw, reference=reference["facts"],
                   correct=score["correct"], format_valid=score["format_valid"], finish_reason=choice.finish_reason,
                   differences=score["errors"] + score["format_errors"])
        return True

    def _run(self):
        try:
            with OpenAI(base_url=self.address, api_key=os.getenv("COPILOT_QWEN_API_KEY") or "EMPTY",
                        max_retries=0, timeout=TIMEOUT_S) as client:
                self._emit("started", model=self.model, window_s=WINDOW.history_s, tasks=TASKS, mode="observe_only")
                deadline = time.monotonic() + WINDOW.step_s
                index = 0
                while not self.stop_event.wait(max(0, deadline - time.monotonic())):
                    try:
                        if self._probe(client, TASKS[index]):
                            index = (index + 1) % len(TASKS)
                    except Exception as exc:
                        self._emit("window_error", error=f"{type(exc).__name__}: {exc}")
                    deadline += WINDOW.step_s
                    while deadline <= time.monotonic():
                        deadline += WINDOW.step_s
        except Exception as exc:
            self._emit("disabled", error=type(exc).__name__)
