import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from agent_core.interaction_domain import compact_model_context
from agent_core.jev_client import JevClient
from agent_core.jev_router import JevInteractionRouter
from agent_core.live_state_summary import LiveStateSummary, build_live_summary
from agent_core.semantic_watchdog import SemanticWatchdog
from agent_core.xplane_interaction import XPLANE_DOMAIN
from external_agent_chat_ui import _compact_control_planner_state_context


class OnlineEvidenceSmokeTest(unittest.TestCase):
    def test_shared_summary_preserves_reversal_order_missing_values_and_gaps(self):
        samples = [SimpleNamespace(timestamp_s=100.0 + t, altitude_ft=1500 + min(t, 30-t)*5,
                                   heading_magnetic_deg=(359 + t/10) % 360) for t in range(31)]
        provider = LiveStateSummary(SimpleNamespace(get_window=Mock(return_value=samples)))
        summary = provider.read()
        self.assertIs(summary["windows"], provider.read()["windows"])
        provider.monitor.get_window.assert_called_once()
        signal = summary["windows"][1]["signals"]["altitude_ft"]
        self.assertEqual(signal["delta"], 0)
        self.assertEqual(signal["max_at_s"], -15)
        self.assertEqual(signal["segments"], [[-30, -15, 1500, 1575], [-15, 0, 1575, 1500]])
        self.assertEqual(summary["windows"][1]["signals"]["heading_magnetic_deg"]["delta"], 3)
        self.assertEqual(summary["windows"][1]["signals"]["airspeed_kts"]["quality"], "unavailable")
        planner = _compact_control_planner_state_context({"summary": summary})
        self.assertEqual(planner["summary"], summary)
        prefix = build_live_summary(samples[:11])
        self.assertEqual(prefix["windows"][1]["signals"]["altitude_ft"]["max"], 1550)
        interrupted = build_live_summary(samples[:10] + samples[15:])
        self.assertFalse(interrupted["windows"][1]["signals"]["altitude_ft"]["trajectory_complete"])
        json.dumps(summary, allow_nan=False)

    def test_watchdog_does_not_resend_full_previous_context_and_errors_are_visible(self):
        plan = {"objective": "maintain target", "guidance": "use measured progress"}
        context = {"available": True, "latest": {"altitude_ft": 1490, "aircraft_systems": {"rpm": [2100]}},
                   "summary": {"schema_version": 2},
                   "aircraft_profile": {"profile_id": "c172", "reactive_policy": {"gains": list(range(100))}},
                   "control": {"active_plan": plan, "active_artifact": plan, "task": {"description": "hold", "previous_plan": plan},
                               "last_event": {"details": plan}, "command_confirmed": True}}
        requests = []
        client = SimpleNamespace(ask=lambda state, questions: requests.append(state) or {
            "answers": {"attention": {"choice": "reason", "confidence": 0.95}}})
        watchdog = SemanticWatchdog(read_context=lambda: context, on_event=lambda e: None,
                                    log=lambda s: None, client=client)
        watchdog.tick()
        watchdog.tick()
        compact = requests[-1]["context"]
        self.assertNotIn("active_artifact", compact["control"])
        self.assertNotIn("reactive_policy", compact["aircraft_profile"])
        self.assertEqual(compact["latest"], context["latest"])
        self.assertEqual(compact["summary"], context["summary"])
        self.assertNotIn("context", requests[-1]["previous_notification"])
        self.assertNotIn("control", requests[-1]["previous_notification"])
        self.assertIn("active_artifact", context["control"])  # Original runtime status is untouched.
        self.assertEqual(compact_model_context(compact), compact)
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-secret"}):
            transport = JevClient()
        transport._http.close()
        transport._http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(
            400, json={"detail": {"error_type": "max_tokens_exceeded"}})))
        try:
            with self.assertRaisesRegex(RuntimeError, "max_tokens_exceeded"):
                transport.ask({}, {})
        finally:
            transport.close()

    def test_confident_control_route_does_not_need_a_second_llm_for_uncertain_update_hint(self):
        def answer(state, questions):
            answers = {name: {"choice": "omit", "confidence": 0.95} for name in questions}
            answers["route"] = {"choice": "control_task", "confidence": 0.96}
            answers["task_update"] = {"choice": "amend_goal", "confidence": 0.57}
            return {"answers": answers}
        router = JevInteractionRouter(SimpleNamespace(ask=answer), domain=XPLANE_DOMAIN)
        decision = router.route("Climb to 1500 feet", {"available": True}, [])
        self.assertEqual(decision.route, "control_task")
        self.assertEqual(decision.source, "jev")
        self.assertEqual(decision.task_update, "unspecified")
        self.assertTrue(decision.analysis("Climb to 1500 feet", active_task=False).requests_control)


if __name__ == "__main__":
    unittest.main()
