"""Focused regressions for issue-level speech and fresh task supervision."""
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agent_core.agent_tools import ChatState
from agent_core.proactive_speech import (CommunicationMemory, SupervisionBrief, parse_targets,
                                        read_speech_choice)
from agent_core.proactive_watchdog import ProactiveEvent
from agent_core.semantic_watchdog import SemanticWatchdog
from external_agent_chat_ui import ExternalAgentChatApp


def speech(message="Measured state is moving away from the goal."):
    return SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(tool_calls=[
        SimpleNamespace(function=SimpleNamespace(name="speak_to_user", arguments=json.dumps({
            "message": message, "evidence": "Current measurements and the desired end state differ.",
            "topic": "goal_tracking", "change": "new", "urgency": "caution", "goal_checks": []})))]))


class ProactiveCommunicationTest(unittest.TestCase):
    def test_same_issue_rephrasing_and_escalation_do_not_become_continuous_speech(self):
        memory = CommunicationMemory()
        def accept(text, change="new", topic="goal_tracking"):
            return memory.accept(topic, change, text, supervision_revision=1, cooldown_s=20,
                                 urgency="routine" if change == "resolved" else "caution")
        self.assertTrue(accept("First deviation notice."))
        self.assertFalse(accept("Same deviation with different numbers."))
        self.assertFalse(accept("The deviation continues.", "repeat"))
        self.assertTrue(accept("A materially different response is needed.", "escalation"))
        self.assertFalse(accept("Slightly worse numerical reading.", "escalation"))
        self.assertTrue(accept("A separate issue.", topic="new_system_fault"))
        self.assertTrue(accept("The goal is met again.", "resolved"))
        self.assertFalse(accept("The goal is still met.", "resolved"))
        memory.record_reply("I just answered the question about another issue.")
        self.assertFalse(accept("Repeat that answer.", "repeat", "another_issue"))
        self.assertEqual(read_speech_choice(speech())["topic"], "goal_tracking")

    def test_new_critical_danger_bypasses_cooldown_for_an_existing_escalation(self):
        memory = CommunicationMemory()
        args = {"topic": "climb_airspeed_decay", "change": "escalation",
                "supervision_revision": 1, "cooldown_s": 20}
        self.assertTrue(memory.accept(message="Tracking needs correction.", urgency="warning", **args))
        self.assertTrue(memory.accept(message="A new loss of control needs immediate attention.", urgency="critical", **args))
        self.assertFalse(memory.accept(message="Repeat the same critical warning.", urgency="critical", **args))
        self.assertFalse(memory.accept("speed_margin", "resolved", "Still an active problem.",
                                       supervision_revision=1, cooldown_s=20, urgency="warning"))

    def test_numeric_targets_are_bound_to_revision_and_comparisons_are_checked(self):
        brief = SupervisionBrief()
        revision = brief.change("Reach the target and maintain it.")["revision"]
        targets = parse_targets({"targets": [{"field": "altitude_ft", "value": 1500,
                                             "operator": "equal", "tolerance": None}]}, {"altitude_ft"})
        self.assertTrue(brief.bind_targets(revision, targets))
        comparison = brief.comparisons({"altitude_ft": 1865})
        self.assertEqual(comparison[0]["relation"], "above")
        self.assertEqual(comparison[0]["current_minus_target"], 365)
        self.assertEqual(brief.comparisons({})[0]["relation"], "unknown")
        candidate = speech()
        arguments = json.loads(candidate.message.tool_calls[0].function.arguments)
        arguments["goal_checks"] = [{"id": "goal-0", "relation": "below"}]
        candidate.message.tool_calls[0].function.arguments = json.dumps(arguments)
        with self.assertRaisesRegex(ValueError, "goal relation mismatch"):
            read_speech_choice(candidate, goal_comparisons=comparison)
        arguments["goal_checks"][0]["relation"] = "above"
        candidate.message.tool_calls[0].function.arguments = json.dumps(arguments)
        self.assertTrue(read_speech_choice(candidate, goal_comparisons=comparison)["notify"])
        brief.change()
        self.assertFalse(brief.bind_targets(revision, targets))
        self.assertEqual(brief.comparisons({"altitude_ft": 1865}), [])

    def test_prose_check_rejects_reversed_goal_statement_and_requests_one_repair(self):
        app = ExternalAgentChatApp.__new__(ExternalAgentChatApp)
        app.supervision, app.communication, app.state = SupervisionBrief(), CommunicationMemory(), ChatState()
        app.model, app._chat_timeout_s = "offline-fake", 8
        app._model_request_overrides = lambda: {}
        app._current_voice_lang = lambda: "en"
        app._log_terminal = Mock()
        choice = speech()
        args = json.loads(choice.message.tool_calls[0].function.arguments)
        args["message"] = "At 1865 feet we are below the 1500 foot target."
        args["goal_checks"] = [{"id": "goal-0", "relation": "above"}]
        choice.message.tool_calls[0].function.arguments = json.dumps(args)
        repaired = speech("Above the target; reduce the deviation.")
        args["message"] = "Above the target; reduce the deviation."
        repaired.message.tool_calls[0].function.arguments = json.dumps(args)
        app.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(side_effect=[SimpleNamespace(choices=[choice]), SimpleNamespace(choices=[repaired])]))))
        check = Mock(side_effect=[{"answers": {"consistency": {"choice": "revise"}}},
                                  {"answers": {"consistency": {"choice": "accept"}}}])
        app.jev_router = SimpleNamespace(client=SimpleNamespace(ask=check))
        app._build_state_context = lambda: {"latest": {"altitude_ft": 1865}, "goal_comparisons": [
            {"id": "goal-0", "field": "altitude_ft", "value": 1500, "relation": "above"}]}
        event = SimpleNamespace(semantic_context={"decision": {"choice": "communicate"}})
        payload = app._request_proactive_speech(event)
        self.assertEqual(payload["reply"], args["message"])
        self.assertEqual(app.client.chat.completions.create.call_count, 2)
        self.assertEqual(check.call_args_list[0].args[0]["goal_comparisons"][0]["relation"], "above")

    def test_task_attention_uses_fresh_observations_instead_of_replaying_busy_events(self):
        context = {"available": True, "latest": {"timestamp_s": 1},
                   "supervision": {"revision": 1, "instructions": ["Monitor my task; I am controlling."]},
                   "communication": {"last_reply": {"message": "A recent direct answer."}},
                   "recent_dialogue": [{"role": "assistant", "content": "A recent direct answer."}]}
        answer = {"answers": {"attention": {"choice": "quiet", "confidence": .9},
                              "task_attention": {"choice": "review", "confidence": .8}}}
        client = SimpleNamespace(ask=Mock(side_effect=lambda *args: answer))
        events = []
        watcher = SemanticWatchdog(read_context=lambda: context, on_event=events.append,
                                  log=Mock(), client=client)
        watcher.tick()
        self.assertEqual(events[0]["decision"]["source"], "task_attention")
        sent_context, questions = client.ask.call_args.args
        self.assertEqual(sent_context["communication"], context["communication"])
        self.assertIn("task_attention", questions)
        watcher.complete_notification(events[0], notified=False)  # User is speaking.
        self.assertIsNone(watcher._deferred)
        answer["answers"]["task_attention"]["choice"] = "quiet"
        context["latest"] = {"timestamp_s": 2}
        watcher.tick()
        self.assertEqual(len(events), 1)
        answer["answers"]["task_attention"]["choice"] = "review"
        watcher.tick()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1]["context"]["latest"]["timestamp_s"], 2)

    def test_newer_dialogue_reply_invalidates_inflight_proactive_result(self):
        app = ExternalAgentChatApp.__new__(ExternalAgentChatApp)
        app._stop_background = threading.Event()
        app.supervision, app.communication, app.state = SupervisionBrief(), CommunicationMemory(), ChatState()
        app._log_terminal = Mock()
        app._append_chat = Mock()
        app._current_voice_lang = lambda: "en"
        app._model_request_overrides = lambda: {}
        app._chat_timeout_s, app.model = 8, "offline-fake"
        app.tools = SimpleNamespace(control_runtime=None)
        app._build_state_context = lambda: {"supervision": app.supervision.snapshot()}
        app.proactive_watchdog = SimpleNamespace(complete_notification=Mock())
        event = ProactiveEvent("semantic_attention", "info", "", .9, [], {},
                              semantic_context={"decision": {"choice": "communicate"}, "context": {}})
        def get_event(**kwargs):
            app._stop_background.set()
            return event
        app.proactive_events = SimpleNamespace(get=get_event, task_done=Mock())
        def complete(**kwargs):
            app.communication.record_reply("The ordinary conversation already answered this.")
            return SimpleNamespace(choices=[speech()])
        app.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
        app._run_proactive_worker()
        app._append_chat.assert_not_called()
        self.assertEqual(app.proactive_watchdog.complete_notification.call_args.kwargs,
                         {"notified": False, "reviewed": True})
        self.assertFalse(hasattr(app, "last_llm_error"))


if __name__ == "__main__":
    unittest.main()
