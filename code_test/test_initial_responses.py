"""Initial response -> native-AP executor -> slow assessment, without network or X-Plane."""
import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

from agent_core.exception_response import EXCEPTION_TOOL
from agent_core.initial_response import InitialResponseLibrary, execution_reference
from agent_core.semantic_watchdog import SemanticWatchdog
from code_test import test_flight_task_semantics as fixtures
from code_test.test_exception_intervention import intervention


class InitialResponseTest(unittest.TestCase):
    setUp = fixtures.TaskSemanticsTest.setUp
    install = fixtures.TaskSemanticsTest.install
    tick = fixtures.TaskSemanticsTest.tick
    app = fixtures.TaskSemanticsTest.app

    def prepare(self):
        library = InitialResponseLibrary(Path(__file__).resolve().parents[1] / "config/initial_responses/c172.json")
        self.install(fixtures.policy([fixtures.stage("hold", fixtures.bundle())]))
        self.tick()
        app = self.app()
        app.initial_response_library = library
        app._show_initial_response = Mock()
        app._build_state_context = self.context
        return library, app

    def context(self):
        return {"available": True, "latest": asdict(self.state), "control": self.runtime.status(),
                "aircraft_profile": {"profile_id": "xp11-default-c172sp-v1"}}

    def test_fast_response_executes_while_reasoning_pending_without_reinstall(self):
        library, app = self.prepare()
        original = self.runtime._active.plan_id
        selected = "response_power_loss_glide"
        calls, events = [], []

        def choose(state, questions):
            calls.append(questions)
            self.assertIn(selected, questions["attention"]["criteria"])
            return {"answers": {"attention": {"choice": selected, "confidence": 0.01}}}

        watcher = SemanticWatchdog(read_context=self.context, on_event=events.append,
            log=Mock(), client=SimpleNamespace(ask=choose), response_options=library.options,
            on_response=app._apply_initial_response)
        watcher.tick()
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["initial_response"]["ok"])
        self.assertEqual(self.runtime._stage_id, "initial_response")
        active = self.runtime._active.plan_id
        self.assertEqual(self.runtime.status()["intervention"]["suspended_task"]["plan"]["plan_id"], original)
        app.client.chat.completions.create.assert_not_called()
        self.tick()
        self.assertEqual(self.runtime._effective_command["vertical"], "vs")
        self.assertFalse(self.runtime._effective_command["capture_altitude"])
        self.assertGreater(len(self.fake.writes), 0)
        watcher.tick()  # Still queries Jev, even though the first LLM event remains pending.
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.runtime._active.plan_id, active)
        self.assertEqual(len(events), 1)
        app._show_initial_response.assert_called_once()

        self.state = replace(self.state, actual_flap_ratio=0.2)
        selected = "response_flap_hold"
        watcher.tick()  # A different first response bypasses pending reasoning and notice cooldown.
        self.assertNotEqual(self.runtime._active.plan_id, active)
        self.assertEqual(len(events), 1)
        self.assertIsNotNone(watcher._deferred)
        self.assertEqual(self.runtime.status()["intervention"]["suspended_task"]["plan"]["plan_id"], original)
        watcher.complete_notification(events[0], notified=False, reviewed=True)
        watcher.tick()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1]["decision"]["choice"], "response_flap_hold")

    def test_binding_preserves_unaffected_skills_and_rejects_unavailable_inputs(self):
        library, _ = self.prepare()
        self.state = replace(self.state, heading_magnetic_deg=95, actual_flap_ratio=0.3)
        context = self.context()
        options = library.options(context)
        self.assertEqual(len(options), 4)
        lateral = library.bind("response_lateral_stabilize", context)["stages"][0]
        skills = {s["skill"]: s["params"] for s in lateral["skills"]}
        self.assertEqual(skills["heading_hold"]["heading_deg"], 95)
        self.assertEqual(skills["altitude_capture"]["altitude_ft"], 1500)
        self.assertEqual(skills["throttle_hold"]["ratio"], 0.7)
        self.assertEqual(lateral["transitions"], [])
        flap = library.bind("response_flap_hold", context)["stages"][0]["skills"]
        self.assertIn(fixtures.skill("set_flaps", ratio=0.3), flap)
        context["latest"]["actual_flap_ratio"] = None
        self.assertNotIn("response_flap_hold", library.options(context))
        context["latest"]["on_ground_any"] = 1
        self.assertEqual(set(library.options(context)), {"response_systems_alert"})
        context["aircraft_profile"]["profile_id"] = "different_aircraft"
        self.assertEqual(library.options(context), {})

    def test_slow_refinement_preserves_original_task_and_rejects_late_results(self):
        library, app = self.prepare()
        original = self.runtime._active.plan_id
        event = {"context": self.context()}
        fast = app._apply_initial_response("response_power_loss_glide", event)
        event["initial_response"] = fast
        response = fixtures.response(intervention(), tool=True)
        response.choices[0].message.tool_calls[0].function.name = EXCEPTION_TOOL
        app.client.chat.completions.create.return_value = response
        assessment, reference = app._request_exception_assessment(SimpleNamespace(semantic_context=event))
        message = json.loads(app.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(message["initial_response_result"]["policy_id"], "response_power_loss_glide")
        self.assertEqual(reference, execution_reference(self.context()))
        result = app._apply_exception_assessment(assessment, reference)
        self.assertTrue(result["ok"], result)
        saved = self.runtime.status()["intervention"]
        self.assertEqual(saved["suspended_task"]["plan"]["plan_id"], original)
        self.assertEqual(saved["initial_response"]["id"], "response_power_loss_glide")
        again = self.runtime.apply_initial_response(library, "response_power_loss_glide", self.context())
        self.assertTrue(again["deduped"])
        old_context = copy.deepcopy(self.context())
        self.install(fixtures.policy([fixtures.stage("pilot_update", fixtures.bundle(1200))]))
        self.assertIsNone(self.runtime.status()["intervention"])
        self.assertEqual(app._apply_exception_assessment(assessment, reference)["error"], "stale_task_generation")
        self.assertEqual(self.runtime.apply_initial_response(library, "response_lateral_stabilize", old_context)["error"],
                         "stale_initial_response")

    def test_notify_only_and_busy_review_retry_do_not_change_controls(self):
        library, app = self.prepare()
        active = self.runtime._active.plan_id
        events = []
        answer = {"answers": {"attention": {"choice": "response_systems_alert", "confidence": 0.02}}}
        watcher = SemanticWatchdog(read_context=self.context, on_event=events.append, log=Mock(),
            client=SimpleNamespace(ask=Mock(return_value=answer)), response_options=library.options,
            on_response=app._apply_initial_response)
        watcher.tick()
        self.assertEqual(self.runtime._active.plan_id, active)
        self.assertEqual(events[0]["initial_response"]["disposition"], "notify_only")
        watcher.complete_notification(events[0], notified=False, reviewed=False)  # User turn was busy.
        answer["answers"]["attention"]["choice"] = "quiet"
        watcher.tick()
        self.assertEqual(len(events), 2)  # Slow reasoning is retried even if Jev is now quiet.
        app._show_initial_response.assert_called_once()


if __name__ == "__main__":
    unittest.main()
