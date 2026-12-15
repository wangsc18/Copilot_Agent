from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_core.agent_tools import AgentToolBridge, parse_tool_arguments_object
from agent_core.control_backend import ControlBackend
from agent_core.control_sequence import parse_control_plan
from agent_core.flight_policy import parse_flight_policy
from agent_core.timed_control_program import compile_timed_control_program
from external_agent_chat_ui import (
    DEFAULT_CONTROL_PLANNER_MAX_TOKENS,
    ExternalAgentChatApp,
    load_env_files,
)

DEFAULT_TASK = "Apply full power until IAS reaches 55 knots while keeping wings level and runway heading."


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call the configured API once per control backend and validate the returned artifact.",
    )
    parser.add_argument(
        "--backend",
        choices=["all", *(item.value for item in ControlBackend)],
        default="all",
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--summary-only", action="store_true")
    return parser.parse_args()


def _state_payload(task: str) -> dict[str, Any]:
    return {
        "pilot_update": task,
        "task": {"task_id": "smoke-task", "description": task, "generation": 1},
        "state_context": {
            "phase": "ground_hold",
            "risks": [],
            "summary": {"token": "[TREND 10s alt→0ft(+0fpm) ias→0kt gs→0kt hdgΔ+0° pit0.0 rol0.0 thr0.00]"},
            "latest": {
                "altitude_ft": 0.0,
                "altitude_msl_m": 0.0,
                "airspeed_kts": 0.0,
                "ground_speed_kts": 0.0,
                "vertical_speed_fpm": 0.0,
                "pitch_deg": 0.0,
                "roll_deg": 0.0,
                "heading_true_deg": 0.0,
                "gear_ratio": 1.0,
                "throttle_cmd": 0.0,
                "throttle_used_ratio": 0.0,
                "flaps_ratio": 0.0,
                "speedbrake_ratio": 0.0,
                "park_brake_ratio": 0.0,
                "left_brake_ratio": 0.0,
                "right_brake_ratio": 0.0,
                "radio_altitude_ft": 0.0,
                "on_ground_any": 1.0,
            },
        },
    }


def _validate(backend: ControlBackend, arguments: dict[str, Any]) -> dict[str, Any]:
    if backend == ControlBackend.SEQUENCE:
        artifact = parse_control_plan(arguments)
        return {"artifact_id": artifact.plan_id, "duration_ticks": artifact.duration_ticks}
    if backend == ControlBackend.TIMED_CODE:
        artifact = compile_timed_control_program(arguments)
        return {"artifact_id": artifact.plan_id, "duration_ticks": artifact.duration_ticks}
    artifact = parse_flight_policy(arguments)
    return {
        "artifact_id": artifact.plan_id,
        "stages": len(artifact.stages),
        "stage_names": [stage.name for stage in artifact.stages],
    }


def _planner_prompt(backend: ControlBackend) -> str:
    fake = SimpleNamespace(
        tools=SimpleNamespace(
            control_backend=backend,
            control_tool_name=backend.tool_name,
        )
    )
    return ExternalAgentChatApp._control_planner_prompt(fake, hidden=False)


def _run_one(client: Any, model: str, backend: ControlBackend, task: str) -> dict[str, Any]:
    tool = AgentToolBridge.tool_schemas(control_backend=backend)[1]
    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _planner_prompt(backend)},
            {"role": "user", "content": json.dumps(_state_payload(task), ensure_ascii=False)},
        ],
        "tools": [tool],
        "tool_choice": {"type": "function", "function": {"name": backend.tool_name}},
        "temperature": 0.0,
        "max_tokens": DEFAULT_CONTROL_PLANNER_MAX_TOKENS,
        "timeout": 15.0,
    }
    model_lower = model.lower()
    base_url = (os.getenv("OPENAI_BASE_URL") or "").lower()
    if "deepseek" in model_lower or "api.deepseek.com" in base_url:
        request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    started = time.perf_counter()
    response = client.chat.completions.create(**request_kwargs)
    latency_ms = int((time.perf_counter() - started) * 1000.0)
    choice = response.choices[0]
    calls = choice.message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != backend.tool_name:
        raise RuntimeError(
            f"expected one {backend.tool_name} call; finish_reason={getattr(choice, 'finish_reason', None)}"
        )
    raw_arguments = calls[0].function.arguments or "{}"
    try:
        arguments = parse_tool_arguments_object(raw_arguments)
    except (json.JSONDecodeError, ValueError) as exc:
        preview = raw_arguments[:500]
        if len(raw_arguments) > len(preview):
            preview += "..."
        raise ValueError(
            f"invalid tool JSON: {exc}; raw_length={len(raw_arguments)}; "
            f"tail={raw_arguments[-20:]!r}; preview={preview!r}"
        ) from exc
    validation = _validate(backend, arguments)
    return {
        "backend": backend.value,
        "tool": backend.tool_name,
        "valid": True,
        "latency_ms": latency_ms,
        "validation": validation,
        "arguments": arguments,
    }


def main() -> int:
    args = _parse_args()
    if not 1 <= args.repeat <= 20:
        raise ValueError("--repeat must be between 1 and 20")
    load_env_files()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing")
    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": api_key, "max_retries": 0}
    if os.getenv("OPENAI_BASE_URL"):
        client_kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
    client = OpenAI(**client_kwargs)
    model = os.getenv("OPENAI_MODEL") or "deepseek-v4-flash"
    backends = list(ControlBackend) if args.backend == "all" else [ControlBackend.from_value(args.backend)]

    failed = False
    results: list[dict[str, Any]] = []
    for repeat_index in range(args.repeat):
        for backend in backends:
            try:
                result = _run_one(client, model, backend, args.task)
            except Exception as exc:  # noqa: BLE001 - CLI must report each independent backend
                failed = True
                result = {
                    "backend": backend.value,
                    "valid": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            result["repeat"] = repeat_index + 1
            results.append(result)
            if args.summary_only:
                result.pop("arguments", None)
            print(json.dumps(result, ensure_ascii=False, indent=2))

    aggregate: list[dict[str, Any]] = []
    for backend in backends:
        backend_results = [item for item in results if item["backend"] == backend.value]
        valid_results = [item for item in backend_results if item["valid"]]
        latency_values = [item["latency_ms"] for item in valid_results]
        aggregate.append(
            {
                "backend": backend.value,
                "valid": len(valid_results),
                "total": len(backend_results),
                "latency_ms_median": (
                    round(statistics.median(latency_values)) if latency_values else None
                ),
                "latency_ms_min": min(latency_values, default=None),
                "latency_ms_max": max(latency_values, default=None),
            }
        )
    print(json.dumps({"aggregate": aggregate}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
