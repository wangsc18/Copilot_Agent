"""Focused request/response checks; no simulator writes or paid API requests."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agent_core.exception_response import EXCEPTION_TOOL
from agent_core.jev_router import JevRoutingDecision
from agent_core.semantic_watchdog import assess_attention
from agent_core.xplane_interaction import XPLANE_DOMAIN
from external_agent_chat_ui import ExternalAgentChatApp


def response(content, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
        content=content, tool_calls=tool_calls or []))])


class RecoveryDialogueTest(unittest.TestCase):
    def app(self):
        app = ExternalAgentChatApp.__new__(ExternalAgentChatApp)
        app.model = "offline-test"
        app.client = Mock()
        app._log_terminal = Mock()
        app._model_request_overrides = lambda: {}
        app._current_voice_lang = lambda: "en"
        app._build_messages = Mock(return_value=[{"role": "user", "content": "Confirm the active plan"}])
        return app

    def test_blank_dialogue_gets_one_non_actuating_repair(self):
        for repaired in (True, False):
            with self.subTest(repaired=repaired):
                app = self.app()
                reply = "The accepted target is still 1500 ft; it has not yet been reached."
                app.client.chat.completions.create.side_effect = [response(" " * 41), response(
                    json.dumps({"reply": reply, "overlay": "Target 1500 ft"}) if repaired else " " * 41)]
                result = app._run_llm_with_tools("Confirm the active plan",
                    interaction_decision=JevRoutingDecision("reasoning"))
                self.assertEqual(app.client.chat.completions.create.call_count, 2)
                self.assertEqual(result[2:], ([], []))
                self.assertEqual(result[0], reply if repaired else
                    "The text reply failed; no new control plan was submitted by this reply.")
                for call in app.client.chat.completions.create.call_args_list:
                    self.assertNotIn("tools", call.kwargs)
                repair = app.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
                self.assertIn("does not change the control plan", repair)

    def test_fallback_router_receives_confirmation_contract_and_spoken_proposal(self):
        app = self.app()
        history = ({"role": "assistant", "content": "Shall I resume the suspended task?"},)
        failed = JevRoutingDecision("reasoning", history=history, source="llm_fallback", domain=XPLANE_DOMAIN)
        app.client.chat.completions.create.return_value = response(json.dumps({
            "route": "control_task", "task_update": "amend_goal", "state_fields": [], "context_groups": []}))
        result = app._fallback_semantic_route("Yes, resume it", {}, failed)
        self.assertTrue(result.analysis("Yes, resume it", active_task=True).requests_control)
        messages = app.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn("CONFIRMING", messages[0]["content"])
        self.assertEqual(json.loads(messages[1]["content"])["dialogue"], list(history))

    def test_exception_and_attention_receive_current_evidence_and_electrical_semantics(self):
        app = self.app()
        current = {"latest": {"timestamp_s": 20, "aircraft_systems": {
            "engines": {"running": [1], "rpm": [1939], "fuel_flow_kg_s": [0.0057]},
            "electrical": {"bus_volts": [24.5], "generator_on": [1]},
            "annunciators": {"low_voltage": 1}}}, "control": {"task": {"generation": 3}}}
        previous = {"latest": {"timestamp_s": 10, "aircraft_systems": {"engines": {"running": [0]}}}}
        event = SimpleNamespace(semantic_context={"context": previous, "previous_observation": previous})
        app._build_state_context = lambda: current
        raw = {"action": "advise", "notify": True, "reply": "Low voltage indicated; check the electrical supply.",
               "overlay": "Low voltage", "reason": "New electrical warning", "evidence": ["Low voltage warning active"],
               "policy": None}
        app.client.chat.completions.create.return_value = response("", [SimpleNamespace(function=SimpleNamespace(
            name=EXCEPTION_TOOL, arguments=json.dumps(raw)))])
        assessment, reference = app._request_exception_assessment(event)
        self.assertEqual(reference["expected_task_generation"], 3)
        self.assertEqual(assessment["action"], "advise")
        messages = app.client.chat.completions.create.call_args.kwargs["messages"]
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["current_context"], current)
        self.assertEqual(payload["historical_trigger"]["previous_observation"], previous)
        self.assertNotIn("context", payload["historical_trigger"])
        self.assertIn("take precedence", messages[0]["content"])
        self.assertIn("not proof of physical system performance", messages[0]["content"])
        client = Mock()
        assess_attention(client, current, previous_observation=previous, domain=XPLANE_DOMAIN)
        sent = client.ask.call_args.args[0]
        self.assertEqual(sent["context"], current)
        self.assertIn("not proof of physical system performance", sent["environment"]["description"])
        self.assertNotIn("failures", sent)


if __name__ == "__main__":
    unittest.main()
