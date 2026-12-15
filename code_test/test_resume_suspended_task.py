"""Focused offline reproduction of the 2026-10-21 interrupted-task resume failures."""
import copy
import json
import unittest

from agent_core.flight_skills import validate_defer
from agent_core.jev_control import parse_jev_goal
from code_test import test_flight_task_semantics as fixtures
from code_test.test_exception_intervention import intervention


def resumed_policy():
    return fixtures.policy([fixtures.stage("resume", [
        fixtures.skill("heading_hold", heading_deg=38),
        fixtures.skill("altitude_capture", altitude_ft=1500, max_vs_fpm=500),
        fixtures.skill("airspeed_hold", airspeed_kts=75, via="throttle"),
    ])], objective="Resume heading 38, 75 kt and 1500 ft", user_targets=[
        {"stage_id": "resume", "skill": skill, "param": param, "value": value,
         "source_text": "Resume the original plan", "basis": "suspended_target",
         "reference_stage_id": "climb"}
        for skill, param, value in (("heading_hold", "heading_deg", 38),
                                   ("altitude_capture", "altitude_ft", 1500),
                                   ("airspeed_hold", "airspeed_kts", 75))
    ])


class ResumeSuspendedTaskTest(unittest.TestCase):
    setUp = fixtures.TaskSemanticsTest.setUp
    install = fixtures.TaskSemanticsTest.install
    tick = fixtures.TaskSemanticsTest.tick
    app = fixtures.TaskSemanticsTest.app

    def interrupt_original(self):
        original = resumed_policy()
        original["stages"][0]["id"] = original["initial_stage"] = "climb"
        original["user_targets"] = []
        self.install(original)
        self.tick()
        raw = intervention()
        raw["policy"]["stages"][0]["skills"][0]["params"]["heading_deg"] = 128
        result = self.runtime.interrupt(parse_jev_goal(raw["policy"]), reason=raw["reason"],
            evidence=raw["evidence"], expected_task_generation=self.runtime.current_task().generation,
            predecessor_plan_id=self.runtime._active.plan_id, expected_stage_revision=self.runtime._stage_revision)
        self.assertTrue(result["ok"], result)
        self.tick()

    def test_resume_binds_saved_targets_repairs_wrong_reference_and_replaces_glide(self):
        self.interrupt_original()
        app = self.app()
        context = app._build_state_context()
        request = app._new_user_request("Resume the original plan", context=context)
        self.assertEqual(request["previous_targets"]["glide_airspeed"]["airspeed_kts"], 68)
        self.assertEqual(request["previous_heading_deg"], 128)
        saved = request["suspended_reference"]["targets_by_stage"]["climb"]
        self.assertEqual(saved["airspeed_hold"]["airspeed_kts"], 75)
        # Request references remain frozen even when the caller changes its context object.
        context["control"]["intervention"]["suspended_task"]["plan"]["stages"][0]["skills"][2]["params"]["airspeed_kts"] = 80
        self.assertEqual(saved["airspeed_hold"]["airspeed_kts"], 75)
        correct = resumed_policy()
        wrong = copy.deepcopy(correct)
        wrong["user_targets"] = [{**wrong["user_targets"][2], "basis": "previous_target"}]
        wrong["user_targets"][0].pop("reference_stage_id")
        app.client.chat.completions.create.side_effect = [
            fixtures.response(wrong, tool=True), fixtures.response(correct, tool=True)]
        generation = self.runtime.current_task().generation
        reply = app._run_initial_control_planner(request["user_text"], request_id=request["request_id"])
        self.assertIn("Plan accepted", reply[0])
        self.assertEqual(app.client.chat.completions.create.call_count, 2)
        retry = json.loads(app.client.chat.completions.create.call_args.kwargs["messages"][1]["content"])
        self.assertIn("suspended_target", retry["protocol_repair"]["validation_error"])
        self.assertGreater(self.runtime.current_task().generation, generation)
        self.assertIsNone(self.runtime.status()["intervention"])
        self.tick()
        self.assertEqual(self.runtime._stage_id, "resume")
        self.assertEqual(self.runtime._effective_command["targets"]["altitude_ft"], 1500)
        self.assertEqual(self.runtime._effective_command["targets"]["heading_magnetic_deg"], 38)
        self.assertEqual(self.runtime._stage()["skills"][2]["params"]["airspeed_kts"], 75)

    def test_airborne_ground_start_reaches_existing_bounded_repair_before_writes(self):
        self.interrupt_original()
        app = self.app()
        ground = fixtures.policy([fixtures.stage("roll", [
            fixtures.skill("ground_track", heading_deg=38),
            fixtures.skill("throttle_hold", ratio=1),
        ])], objective="Take off to 1500 feet", user_targets=[])
        corrected = resumed_policy()
        corrected["user_targets"] = []
        before = list(self.fake.writes)
        calls = []
        def provider(**kwargs):
            self.assertEqual(self.fake.writes, before)
            calls.append(kwargs)
            return fixtures.response(ground if len(calls) == 1 else corrected, tool=True)
        app.client.chat.completions.create.side_effect = provider
        reply = app._run_initial_control_planner("Take off to 1500 feet")
        self.assertIn("Plan accepted", reply[0])
        self.assertEqual(len(calls), 2)
        repair = json.loads(calls[1]["messages"][1]["content"])["protocol_repair"]
        self.assertIn("airborne above departure handoff", repair["validation_error"])
        self.assertEqual(self.runtime._stage_id, "resume")

    def test_unavailable_recovery_explained_without_installing_wait_or_clearing_saved_task(self):
        self.interrupt_original()
        app = self.app()
        reason = "Engine RPM and fuel flow are still zero; restore engine operation before requesting the climb again."
        deferred = {"schema_version": 3, "update": "defer", "reason": reason}
        app.client.chat.completions.create.return_value = fixtures.response(deferred, tool=True)
        active, saved, writes = self.runtime._active, self.runtime.status()["intervention"], list(self.fake.writes)
        reply = app._run_initial_control_planner("The fault is cleared; resume the original plan")
        self.assertEqual(reply[0], reason)
        self.assertIn("DEFERRED", reply[2][0])
        self.assertIs(self.runtime._active, active)
        self.assertEqual(self.runtime.status()["intervention"], saved)
        self.assertEqual(self.fake.writes, writes)
        self.assertTrue(any("[control_request_deferred]" in c.args[0] for c in app._log_terminal.call_args_list))
        with self.assertRaises(ValueError):
            validate_defer({**deferred, "stages": resumed_policy()["stages"]})


if __name__ == "__main__":
    unittest.main()
