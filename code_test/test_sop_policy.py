import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_core import Action, ActionPlan, ActionType, ControlMode, FlightSnapshot
from agent_core.copilot_guard_executor import ActionGuard
from agent_core.sop_policy import SopPolicy, load_sop_policy


def make_snapshot() -> FlightSnapshot:
    return FlightSnapshot(
        timestamp_s=0.0,
        altitude_ft=1000.0,
        altitude_msl_m=300.0,
        airspeed_kts=90.0,
        ground_speed_kts=50.0,
        vertical_speed_fpm=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        heading_true_deg=0.0,
        gear_ratio=1.0,
        throttle_cmd=0.2,
        throttle_used_ratio=0.2,
        flaps_ratio=0.0,
        speedbrake_ratio=0.0,
        park_brake_ratio=1.0,
        left_brake_ratio=1.0,
        right_brake_ratio=1.0,
    )


class TestSopPolicy(unittest.TestCase):
    def test_load_json_policy(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "sop_policy.json"
            path.write_text(
                """
                {
                  "version": 2,
                  "prompt_rules": ["Rule A"],
                  "action_rules": {
                    "set_flaps": {
                      "blocked_risks": ["overspeed_risk"],
                      "message": "No flaps in overspeed."
                    }
                  }
                }
                """,
                encoding="utf-8",
            )
            policy = load_sop_policy(pathlib.Path(td))
            self.assertEqual(policy.version, 2)
            self.assertIn("Rule A", policy.prompt_summary())
            self.assertIn("set_flaps", policy.action_rules)

    def test_missing_policy_uses_default(self):
        with tempfile.TemporaryDirectory() as td:
            policy = load_sop_policy(pathlib.Path(td))
            self.assertIsInstance(policy, SopPolicy)
            self.assertTrue(policy.warnings)
            self.assertIn("set_flaps", policy.action_rules)

    def test_invalid_policy_uses_default(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "sop_policy.json"
            path.write_text("{not-json", encoding="utf-8")
            policy = load_sop_policy(pathlib.Path(td))
            self.assertTrue(policy.warnings)
            self.assertIn("set_flaps", policy.action_rules)

    def test_guard_blocks_sop_violation(self):
        policy = SopPolicy.default()
        guard = ActionGuard(sop_policy=policy)
        plan = ActionPlan(
            requested_by="test",
            mode=ControlMode.ASSISTED,
            actions=[Action(type=ActionType.SET_FLAPS, value=0.5, reason="test")],
        )
        situation = type("Situation", (), {"phase": "cruise", "risks": ["overspeed_risk"]})()
        result = guard.check(plan, make_snapshot(), situation)
        self.assertFalse(result.allowed)
        self.assertTrue(any("SOP blocks flap change" in item for item in result.violations))

    def test_guard_allows_when_sop_not_hit(self):
        policy = SopPolicy.default()
        guard = ActionGuard(sop_policy=policy)
        plan = ActionPlan(
            requested_by="test",
            mode=ControlMode.ASSISTED,
            actions=[Action(type=ActionType.SET_FLAPS, value=0.2, reason="test")],
        )
        situation = type("Situation", (), {"phase": "cruise", "risks": []})()
        result = guard.check(plan, make_snapshot(), situation)
        self.assertTrue(result.allowed)


if __name__ == "__main__":
    unittest.main()
