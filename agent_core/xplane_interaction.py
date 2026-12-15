from __future__ import annotations

from .agent_tools import FastCommandRouter, FastPathDecision
from .interaction_domain import InteractionDomain
from .navigation_context import NAVIGATION_QUERY_FIELDS


XPLANE_DOMAIN = InteractionDomain(
    name="xplane",
    description=("Collaborative flight simulation in X-Plane. Altitude is MSL feet, speeds are knots, "
                 "vertical speed is feet/minute and attitudes are degrees. Navigation readings require "
                 "valid signals. latest.aircraft_systems contains engine, fuel, electrical, anti-ice "
                 "and annunciator readings. Null/missing readings are unknown, not healthy or zero. "
                 "Array indices identify individual engines, buses or tanks; zero fuel may also mean an unused tank. "
                 "Indicated engine temperature units are aircraft-configured C/F, not necessarily Celsius. "
                 "Actuator and switch commands are not proof of physical system performance. "
                 "An active subsystem warning can need assessment even while flight remains stable; "
                 "the reasoning layer has applicable domain reference material. "
                 "Aircraft configuration and capabilities come from aircraft_profile."),
    readout_fields={
        "altitude_ft": "Current MSL altitude, feet", "airspeed_kts": "Indicated airspeed, knots",
        "ground_speed_kts": "Ground speed, knots", "vertical_speed_fpm": "Vertical speed, feet/minute",
        "heading_true_deg": "True heading, degrees", "pitch_deg": "Pitch attitude, degrees",
        "roll_deg": "Bank angle, degrees", "throttle_cmd": "Throttle position",
        "flaps_ratio": "Flap position", "gear_ratio": "Landing gear position",
        "flight_state": "A summary of measured motion and attitude; phase classification or diagnosis requires reasoning",
        **{name: f"Navigation instrument readout: {name}" for name in sorted(NAVIGATION_QUERY_FIELDS)},
    },
    context_groups={"flight_dynamics": ("latest",), "recent_trends": ("summary",),
                    "navigation": ("navigation",), "aircraft_profile": ("aircraft_profile",)},
    planning_groups=("flight_dynamics", "recent_trends", "aircraft_profile"),
)


def dispatch_xplane_interaction(decision, tools, prompt: str, *, lang: str):
    if decision.route == "cancel_control":
        result = tools.handle_control_cancel_command(prompt, analysis=decision.analysis(prompt, active_task=True))
        reply = "Co-pilot control stopped." if lang == "en" else "已停止副驾驶控制。"
        return FastPathDecision(True, "jev_cancel", reply, reply, tool_result=result)
    if decision.route in {"acknowledge", "clarify"}:
        if decision.route == "acknowledge":
            reply = "Acknowledged." if lang == "en" else "收到。"
        else:
            reply = "Which information or action do you mean?" if lang == "en" else "请说明你希望查询的信息或执行的操作。"
        return FastPathDecision(True, "jev_" + decision.route, reply, reply)
    mixed_update = decision.route in {"control_task", "task_feedback"} and bool(decision.state_fields)
    if decision.route != "state_readout" and not mixed_update:
        return None
    result = tools.execute("get_flight_state", {})
    if not result.get("ok"):
        reply = "Current state is unavailable." if lang == "en" else "当前无法读取飞机状态。"
    else:
        formatter = FastCommandRouter(tools)
        parts = []
        for field in decision.state_fields:
            requested = (("altitude_ft", "airspeed_kts", "vertical_speed_fpm", "pitch_deg", "roll_deg")
                         if field == "flight_state" else (field,))
            rendered = formatter._format_requested_state_summary(result, "", lang=lang, requested_fields=requested)
            parts.append(rendered[0] if rendered else (f"{field} unavailable." if lang == "en" else f"未读取到 {field}。"))
        reply = " ".join(parts)
    if mixed_update:
        return FastPathDecision(True, "control_sequence_defer", reply, reply[:120], run_slow=True,
                                tool_result={"deferred_to": tools.control_tool_name, "readout": result})
    return FastPathDecision(True, "jev_state_readout", reply, reply[:120], tool_result=result)
