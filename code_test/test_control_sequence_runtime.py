import pathlib
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.control_authority import ControlRuntimeMode
from agent_core.control_sequence import encode_control_vectors
from agent_core.control_sequence_runtime import ControlSequenceRuntime


class TestControlSequenceRuntime(unittest.TestCase):
    def _runtime(self, mode=ControlRuntimeMode.ACTIVE):
        writes = []

        def write(plan):
            writes.append(plan)
            return {"ok": True, "executed": [item.type.value for item in plan.actions]}

        runtime = ControlSequenceRuntime(
            write_action=write,
            mode=mode,
        )
        runtime.authorize_task("recover from training event")
        return runtime, writes

    @staticmethod
    def _plan(value=10, *, continuing=True, ticks=50):
        vector = (value, 0, 0, 50, 0, 0, 1, 0)
        return encode_control_vectors([vector] * ticks, continue_after=continuing)

    def test_runtime_uses_same_10hz_clock_as_plan(self):
        runtime, writes = self._runtime()
        first = (10, 0, 0, 50, 0, 0, 1, 0)
        second = (20, 0, 0, 50, 0, 0, 1, 0)
        plan = encode_control_vectors([first, second] + [second] * 48)
        runtime.submit(plan)
        runtime._started_monotonic = 100.0
        runtime._tick(100.00)
        runtime._tick(100.10)
        self.assertEqual(len(writes), 2)
        self.assertEqual(runtime.control_hz, 10.0)
        self.assertEqual(writes[0].actions[0].value, 0.10)
        self.assertEqual(writes[1].actions[0].value, 0.20)
        self.assertEqual(len(writes[0].actions), 8)

    def test_runtime_does_not_advance_before_10hz_boundary(self):
        runtime, writes = self._runtime()
        first = (10, 0, 0, 50, 0, 0, 1, 0)
        second = (20, 0, 0, 50, 0, 0, 1, 0)
        runtime.submit(encode_control_vectors([first, second] + [second] * 48))
        runtime._started_monotonic = 100.0

        runtime._tick(100.099)

        self.assertEqual(writes[0].actions[0].value, 0.10)

    def test_runtime_rejects_rate_different_from_plan(self):
        with self.assertRaisesRegex(ValueError, "must match plan tick rate"):
            ControlSequenceRuntime(
                write_action=lambda _plan: {"ok": True},
                mode=ControlRuntimeMode.SHADOW,
                control_hz=20.0,
            )

    def test_submit_and_tick_have_no_monitor_dependency(self):
        runtime, writes = self._runtime()
        result = runtime.submit(self._plan())
        self.assertTrue(result["ok"])
        runtime._started_monotonic = 100.0
        runtime._tick(100.0)
        self.assertEqual(len(writes), 1)
        self.assertEqual(len(writes[0].actions), 8)

    def test_new_authorization_replaces_active_plan_and_keeps_previous_task(self):
        runtime, writes = self._runtime()
        previous = runtime.current_task()
        self.assertIsNotNone(previous)
        self.assertTrue(runtime.submit(self._plan())["ok"])

        updated = runtime.authorize_task("target reached; level off")

        self.assertEqual(updated.previous_description, previous.description)
        self.assertIsNotNone(updated.previous_plan)
        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "task_replaced")
        self.assertEqual(len(writes[-1].actions), 3)

    def test_authorize_and_submit_atomically_replaces_task_and_plan(self):
        runtime, writes = self._runtime()
        previous_auth = runtime.current_task()
        previous_plan = self._plan(10)
        next_plan = self._plan(20)
        self.assertTrue(runtime.submit(previous_plan)["ok"])
        runtime.drain_events()

        result = runtime.authorize_and_submit(
            "level off now",
            next_plan,
            source="control_planner",
            expected_current_generation=previous_auth.generation,
        )

        current = runtime.current_task()
        self.assertTrue(result["ok"])
        self.assertEqual(result["disposition"], "replaced")
        self.assertEqual(current.task_id, result["task_id"])
        self.assertEqual(current.generation, previous_auth.generation + 1)
        self.assertEqual(current.previous_description, previous_auth.description)
        self.assertEqual(current.previous_plan["plan_id"], previous_plan.plan_id)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], next_plan.plan_id)
        self.assertEqual(writes, [])
        events = runtime.drain_events()
        self.assertTrue(any(event.reason == "task_replaced" for event in events))
        self.assertTrue(any(event.reason == "plan_replaced" for event in events))

    def test_authorize_and_submit_stale_generation_has_no_side_effects(self):
        runtime, writes = self._runtime()
        previous_auth = runtime.current_task()
        previous_plan = self._plan(10)
        self.assertTrue(runtime.submit(previous_plan)["ok"])
        runtime.drain_events()

        result = runtime.authorize_and_submit(
            "level off now",
            self._plan(20),
            expected_current_generation=previous_auth.generation + 1,
        )

        current = runtime.current_task()
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "stale_task_generation")
        self.assertEqual(current.task_id, previous_auth.task_id)
        self.assertEqual(current.generation, previous_auth.generation)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], previous_plan.plan_id)
        self.assertEqual(runtime.drain_events(), [])
        self.assertEqual(writes, [])

    def test_authorize_and_submit_invalid_plan_preserves_existing_state(self):
        runtime, writes = self._runtime()
        previous_auth = runtime.current_task()
        previous_plan = self._plan(10)
        self.assertTrue(runtime.submit(previous_plan)["ok"])
        invalid_plan = replace(self._plan(20), duration_ticks=49)
        runtime.drain_events()

        with self.assertRaisesRegex(ValueError, "non-terminal plans must contain exactly"):
            runtime.authorize_and_submit(
                "level off now",
                invalid_plan,
                expected_current_generation=previous_auth.generation,
            )

        current = runtime.current_task()
        self.assertEqual(current.task_id, previous_auth.task_id)
        self.assertEqual(current.generation, previous_auth.generation)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], previous_plan.plan_id)
        self.assertEqual(runtime.drain_events(), [])
        self.assertEqual(writes, [])

    def test_replan_event_and_atomic_queue_switch(self):
        runtime, _writes = self._runtime(ControlRuntimeMode.SHADOW)
        first = self._plan(10)
        second = self._plan(20)
        runtime.submit(first)
        runtime._started_monotonic = 100.0
        runtime._tick(101.9)
        self.assertFalse(any(event.status == "replan_required" for event in runtime.drain_events()))
        runtime._tick(102.0)
        self.assertTrue(any(event.status == "replan_required" for event in runtime.drain_events()))
        self.assertEqual(runtime.submit(second, predecessor_plan_id=first.plan_id)["disposition"], "queued")
        runtime._tick(105.0)
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], second.plan_id)

    def test_replan_can_replace_active_plan_immediately(self):
        runtime, _writes = self._runtime(ControlRuntimeMode.SHADOW)
        first = self._plan(10)
        second = self._plan(20)
        runtime.submit(first)
        result = runtime.submit(
            second,
            predecessor_plan_id=first.plan_id,
            replace_active=True,
        )

        self.assertEqual(result["disposition"], "replaced")
        self.assertEqual(runtime.status()["active_plan"]["plan_id"], second.plan_id)
        self.assertIsNone(runtime.status()["queued_plan_id"])

    def test_missing_replan_hands_back_after_grace(self):
        runtime, _writes = self._runtime(ControlRuntimeMode.SHADOW)
        plan = self._plan()
        runtime.submit(plan)
        runtime._started_monotonic = 100.0
        runtime._tick(105.51)
        self.assertIsNone(runtime.status()["active_plan"])
        self.assertEqual(runtime.status()["reason"], "planner_timeout")

    def test_terminal_plan_completes_without_replan(self):
        runtime, _writes = self._runtime(ControlRuntimeMode.SHADOW)
        plan = self._plan(continuing=False, ticks=10)
        runtime.submit(plan)
        runtime._started_monotonic = 100.0
        runtime._tick(101.0)
        events = runtime.drain_events()
        self.assertIsNone(runtime.status()["active_plan"])
        self.assertTrue(any(event.status == "completed" for event in events))


if __name__ == "__main__":
    unittest.main()
