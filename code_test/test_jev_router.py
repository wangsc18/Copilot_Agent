import json
import os
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from agent_core.agent_tools import ChatState
from agent_core.jev_control import JevClient
from agent_core.jev_router import JevInteractionRouter, JevRoutingDecision
from agent_core.proactive_speech import CommunicationMemory, SupervisionBrief
from agent_core.proactive_watchdog import ProactiveEvent
from agent_core.xplane_interaction import XPLANE_DOMAIN, dispatch_xplane_interaction
from agent_core.semantic_watchdog import SemanticWatchdog
from agent_core.utterance_analysis import UtteranceAct
from external_agent_chat_ui import ExternalAgentChatApp


class JevRouterSmokeTest(unittest.TestCase):
    def test_mixed_query_keeps_task_update_and_semantic_alert_keeps_model_reply(self):
        tools = SimpleNamespace(
            control_tool_name="execute_jev_goal",
            execute=Mock(return_value={"ok": True, "state": {"latest": {"altitude_ft": 2400}}}),
        )
        decision = JevRoutingDecision(
            "control_task", state_fields=("altitude_ft",),
            task_update="replace_goal", domain=XPLANE_DOMAIN,
        )
        result = dispatch_xplane_interaction(
            decision, tools, "Report altitude and descend to 1500 feet.", lang="en",
        )
        self.assertIn("2400", result.immediate_reply)
        self.assertTrue(result.run_slow)
        self.assertEqual(result.kind, "control_sequence_defer")
        self.assertEqual(result.tool_result["deferred_to"], "execute_jev_goal")

        event = ProactiveEvent(
            "semantic_attention", "info", "", 0.95, [], {},
            semantic_context={"decision": {"choice": "communicate"}, "context": {}},
        )
        stop = threading.Event()
        reply = "Altitude is still increasing despite the descent target. Review the active strategy."
        complete = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="tool_calls", message=SimpleNamespace(tool_calls=[SimpleNamespace(
                function=SimpleNamespace(name="speak_to_user", arguments=json.dumps({
                    "message": reply, "evidence": "Altitude is increasing rather than decreasing.",
                    "topic": "goal_tracking", "change": "new", "urgency": "caution", "goal_checks": []})))]),
        )]))
        forbidden = Mock(side_effect=AssertionError("Legacy alert text must not replace semantic output"))
        app = ExternalAgentChatApp.__new__(ExternalAgentChatApp)
        app.__dict__.update(
            _stop_background=stop,
            supervision=SupervisionBrief(), communication=CommunicationMemory(), state=ChatState(), _chat_timeout_s=8,
            proactive_watchdog=SimpleNamespace(complete_notification=Mock(), cooldown_s=20),
            tools=SimpleNamespace(control_runtime=Mock()),
            proactive_events=SimpleNamespace(get=lambda **kwargs: event, task_done=stop.set),
            client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete))),
            model="test-model", _current_voice_lang=lambda: "en", _model_request_overrides=lambda: {},
            _looks_english=forbidden, _build_proactive_bilingual_reply=forbidden,
            _build_proactive_voice_alert=forbidden,
            root=SimpleNamespace(after=lambda delay, callback: callback()),
            _send_overlay_to_plugin=Mock(), _append_chat=Mock(), _set_status=Mock(),
            _speak_backend_result=Mock(), _log_terminal=Mock(),
        )
        brief = "I am flying. Monitor the descent to 1500 feet."
        app._bind_monitoring_targets = Mock()
        app._handle_supervision(JevRoutingDecision("handover_and_supervise"), brief)
        app.tools.control_runtime.request_cancel.assert_called_once_with(source="handover_and_supervise")
        app._handle_supervision(JevRoutingDecision("supervise", task_update="amend_goal"), "Also monitor heading.")
        app._build_state_context = lambda: {"available": True, "latest": {"altitude_ft": 2400},
                                            "supervision": app.supervision.snapshot()}
        event.semantic_context["context"] = app._build_state_context()
        ExternalAgentChatApp._run_proactive_worker(app)
        self.assertIsNone(app.last_llm_error)
        call = complete.call_args.kwargs
        self.assertEqual([tool["function"]["name"] for tool in call["tools"]], ["speak_to_user"])
        self.assertEqual(call["tool_choice"], "auto")
        self.assertEqual(json.loads(call["messages"][-1]["content"])["latest_context"]["supervision"]["instructions"],
                         [brief, "Also monitor heading."])
        app._append_chat.assert_called_once_with("Agent", reply)
        app._speak_backend_result.assert_called_once_with(reply, verbatim=True)
        app._send_overlay_to_plugin.assert_called_once_with(reply[:90])
        forbidden.assert_not_called()

        for cancel in (False, True):
            stop.clear()
            app._append_chat.reset_mock()
            app._speak_backend_result.reset_mock()
            complete.reset_mock()
            if cancel:
                app._handle_supervision(JevRoutingDecision("end_supervision"), "Stop monitoring this goal.")
            complete.return_value.choices[0] = SimpleNamespace(finish_reason="stop",
                message=SimpleNamespace(content="Internal thought, never an announcement", tool_calls=[]))
            ExternalAgentChatApp._run_proactive_worker(app)
            self.assertEqual(complete.call_count, 0 if cancel else 1)
            app._append_chat.assert_not_called()
            app._speak_backend_result.assert_not_called()
        app._voice_ptt_pressed = True
        ExternalAgentChatApp._speak_proactive_result(app, reply, 0)
        app._speak_backend_result.assert_not_called()

    def test_attention_and_routing_use_top_choice_without_confidence_gate(self):
        events = []
        response = {"answers": {"attention": {"choice": "quiet", "confidence": 0.95}}}
        client = SimpleNamespace(ask=Mock(side_effect=lambda *args: response))
        context = {"available": True, "latest": {"airspeed_kts": 10}}
        watchdog = SemanticWatchdog(read_context=lambda: context, on_event=events.append,
                                    log=lambda _: None, client=client)
        watchdog.tick()
        self.assertEqual(events, [])  # No local airspeed rule makes the semantic decision.
        response["answers"]["attention"]["choice"] = "reason"
        response["answers"]["attention"]["confidence"] = 0.06
        watchdog.tick()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["decision"]["confidence"], 0.06)
        watchdog.tick()
        self.assertEqual(len(events), 1)  # An in-flight assessment is still not duplicated.
        self.assertEqual(events[0]["context"], context)

        def uncertain(state, questions):
            answers = {key: {"choice": "omit", "confidence": 0.95} for key in questions}
            answers["route"] = {"choice": "cancel_control", "confidence": 0.45}
            answers["task_update"] = {"choice": "none", "confidence": 0.9}
            return {"answers": answers}

        router = JevInteractionRouter(SimpleNamespace(ask=uncertain), domain=XPLANE_DOMAIN)
        decision = router.route("Maybe stop?", context, [])
        self.assertEqual(decision.source, "jev")
        self.assertEqual(decision.route, "cancel_control")
        self.assertEqual(decision.confidence, 0.45)
        self.assertTrue(decision.analysis("Maybe stop?", active_task=True).has(UtteranceAct.CANCEL))

        for route, update in (("state_readout", "none"), ("control_task", "amend_goal")):
            def choose(state, questions):
                answers = {key: {"choice": "omit", "confidence": 0.0} for key in questions}
                answers["route"]["choice"] = route
                answers["task_update"]["choice"] = update
                answers["field_altitude_ft"]["choice"] = "include"
                return {"answers": answers}
            router = JevInteractionRouter(SimpleNamespace(ask=choose), domain=XPLANE_DOMAIN)
            decision = router.route("Current request", context, [])
            self.assertEqual(decision.source, "jev")
            self.assertEqual(decision.route, route)
            self.assertEqual(decision.state_fields, ("altitude_ft",))
            self.assertEqual(decision.task_update, update)

    def test_voice_route_readout_context_control_and_fallback(self):
        context = {
            "available": True, "error": None, "risks": [], "phase": "initial_climb",
            "latest": {"altitude_ft": 1490, "airspeed_kts": 85}, "summary": {"token": "climbing"},
            "navigation": {"hsi_source": {"label": "gps1"}}, "workflow": {"stage_id": "climb"},
            "aircraft_profile": {"id": "c172"},
            "control": {"backend": "jev_control", "task": {"description": "Climb", "valid": True}},
        }
        requests = []
        cases = iter(("state_readout", "reasoning", "control_task", "cancel_control", "error"))

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            case = next(cases)
            if case == "error":
                return httpx.Response(503)
            answers = {name: {"choice": "omit", "confidence": 0.9} for name in body["questions"]}
            answers["route"]["choice"] = case
            answers["task_update"]["choice"] = "amend_goal" if case == "control_task" else "none"
            for name in ("history_0", "history_1", "context_navigation"):
                if name in answers:
                    answers[name]["choice"] = "include"
            if case == "state_readout":
                answers["field_altitude_ft"]["choice"] = "include"
            return httpx.Response(200, json={"answers": answers})

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-key"}):
            client = JevClient()
        client._http.close()
        client._http = httpx.Client(transport=httpx.MockTransport(respond))
        router = JevInteractionRouter(client, domain=XPLANE_DOMAIN)
        slow_calls = []
        dispatched = []
        logs = []
        state = ChatState(history=[
            {"role": "user", "content": "Report our altitude."},
            {"role": "assistant", "content": "Altitude 1400 feet."},
            {"role": "user", "content": "Unrelated conversation."},
            {"role": "assistant", "content": "Unrelated reply."},
        ])
        tools = SimpleNamespace(
            control_backend=SimpleNamespace(value="jev_control"), control_tool_name="execute_jev_goal",
            execute=Mock(return_value={"ok": True, "state": {"latest": {"altitude_ft": 1510}}}),
            handle_control_cancel_command=Mock(return_value={"ok": True}),
        )
        app = SimpleNamespace(
            jev_router=router, tools=tools, state=state, communication=CommunicationMemory(),
            root=SimpleNamespace(after=lambda delay, callback: callback()),
            voice=SimpleNamespace(transition=Mock()), _current_voice_lang=lambda: "en",
            _current_ui_lang=lambda: "en", _build_state_context=lambda: context,
            _build_strategy_context=lambda: {}, _build_sop_prompt_section=Mock(return_value="SOP"),
            _log_terminal=logs.append, _set_status=Mock(), _append_chat=Mock(),
            _send_overlay_to_plugin=Mock(), _speak_backend_result=Mock(), _drain_pending_voice_prompt=Mock(),
            _show_backend_agent_reply=False, _show_backend_reply_for_voice_tasks=False,
            _run_slow_turn=lambda *args, **kwargs: slow_calls.append((args, kwargs)),
            _voice_auto_submit_enabled=True, _voice_pilot_final_last_handled="",
            _allow_gateway_tts=Mock(), _classify_voice_final=Mock(side_effect=AssertionError("legacy voice filter")),
            _submit_user_prompt=lambda text, **kwargs: dispatched.append((text, kwargs)),
            _pending_voice_prompts=queue.Queue(), fast_inflight=False, llm_inflight=False,
        )
        try:
            with patch("external_agent_chat_ui.analyze_utterance", side_effect=AssertionError("keyword analysis")), \
                 patch("agent_core.agent_tools.FastCommandRouter.route", side_effect=AssertionError("legacy router")):
                prompt = "Tell me that reading again, without changing anything."
                self.assertTrue(ExternalAgentChatApp._maybe_submit_voice_final(app, prompt))
                self.assertEqual(len(dispatched), 1)
                self.assertEqual(requests, [])  # No API work on the UI thread.
                state.append("user", prompt)
                ExternalAgentChatApp._run_fast_then_slow_turn(app, prompt)
                self.assertEqual(len(requests), 1)
                self.assertIn("Report our altitude.", requests[0]["state"]["dialogue"][0]["content"])
                self.assertEqual(slow_calls, [])
                self.assertIn("1510", state.history[-1]["content"])  # Refreshed measurement, not routing snapshot.
                tools.execute.assert_called_once_with("get_flight_state", {})

                ExternalAgentChatApp._run_fast_then_slow_turn(app, "Why did that indication change?", source="text_input")
                decision = slow_calls[-1][1]["interaction_decision"]
                self.assertFalse(slow_calls[-1][1]["force_control_plan"])
                messages = ExternalAgentChatApp._build_messages(app, "Why did that indication change?", interaction_decision=decision)
                state_message = next(item["content"] for item in messages if item["content"].startswith("state_context="))
                filtered = json.loads(state_message.split("=", 1)[1])
                self.assertIn("navigation", filtered)
                self.assertNotIn("workflow", filtered)
                self.assertNotIn("Unrelated conversation.", json.dumps(messages))
                app._build_sop_prompt_section.assert_not_called()

                ExternalAgentChatApp._run_fast_then_slow_turn(app, "Ease off a little and carry on.", source="text_input")
                self.assertTrue(slow_calls[-1][1]["force_control_plan"])
                decision = slow_calls[-1][1]["interaction_decision"]
                self.assertTrue(slow_calls[-1][1]["utterance_analysis"].requests_control)
                self.assertEqual(decision.task_update, "amend_goal")
                self.assertIn(4, decision.history_indices)  # Last pilot turn survives optional filtering.
                self.assertEqual(decision.history[-1]["content"], prompt)
                self.assertIn("latest", decision.filter_context(context, planning=True))
                self.assertIn("summary", decision.filter_context(context, planning=True))
                self.assertEqual(ExternalAgentChatApp._rewrite_tool_call_by_intent(app, "pitch angle 5", "get_flight_state", {}),
                                 ("get_flight_state", {}, None))

                ExternalAgentChatApp._run_fast_then_slow_turn(app, "Leave the flying to me now.", source="text_input")
                self.assertTrue(tools.handle_control_cancel_command.call_args.kwargs["analysis"].has(UtteranceAct.CANCEL))
                self.assertEqual(len(slow_calls), 2)
                ExternalAgentChatApp._run_fast_then_slow_turn(app, "Explain the latest change.", source="text_input")
                fallback = slow_calls[-1][1]["interaction_decision"]
                self.assertEqual(fallback.source, "llm_fallback")
                self.assertEqual(fallback.filter_context(context)["latest"], context["latest"])
                self.assertNotIn("phase", fallback.filter_context(context))
                self.assertNotIn("workflow", fallback.filter_context(context))
                self.assertFalse(any("[fast/slow error]" in line for line in logs), logs)
                self.assertEqual(len(requests), 5)
        finally:
            router.close()


if __name__ == "__main__":
    unittest.main()
