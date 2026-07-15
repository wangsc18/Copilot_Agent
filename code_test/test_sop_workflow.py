import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_core import FlightSnapshot
from agent_core.sop_workflow import SopWorkflowEngine, load_sop_workflow


def make_snapshot(**overrides):
    data = dict(
        timestamp_s=0.0,
        altitude_ft=1000.0,
        altitude_msl_m=300.0,
        airspeed_kts=0.0,
        ground_speed_kts=0.0,
        vertical_speed_fpm=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        heading_true_deg=0.0,
        gear_ratio=1.0,
        throttle_cmd=0.0,
        throttle_used_ratio=0.0,
        flaps_ratio=0.0,
        speedbrake_ratio=0.0,
        park_brake_ratio=1.0,
        left_brake_ratio=0.0,
        right_brake_ratio=0.0,
    )
    data.update(overrides)
    return FlightSnapshot(**data)


class FakeSituation:
    def __init__(self, phase="ground_hold", risks=None):
        self.phase = phase
        self.risks = [] if risks is None else risks


class TestSopWorkflow(unittest.TestCase):
    def test_default_workflow_reports_current_step(self):
        engine = SopWorkflowEngine()
        report = engine.infer_report(FakeSituation("ground_hold"), make_snapshot())
        self.assertEqual(report.stage_id, "ground_hold")
        self.assertIn("parking_brake_set", report.completed_step_ids)
        self.assertEqual(report.active_step_id, "flight_controls_check")
        self.assertEqual(report.next_stage_id, "before_takeoff")

    def test_phase_advances_workflow_stage(self):
        engine = SopWorkflowEngine()
        report = engine.infer_report(
            FakeSituation("takeoff_roll"),
            make_snapshot(ground_speed_kts=45.0, airspeed_kts=42.0, throttle_used_ratio=0.8),
        )
        self.assertEqual(report.stage_id, "takeoff_roll")
        self.assertIn("takeoff_power_set", report.completed_step_ids)
        self.assertIn("airspeed_alive", report.completed_step_ids)

    def test_confirmation_completes_active_step(self):
        engine = SopWorkflowEngine()
        self.assertTrue(engine.confirm_step("flight_controls_check", stage_id="ground_hold"))
        report = engine.infer_report(FakeSituation("ground_hold"), make_snapshot())
        self.assertIn("flight_controls_check", report.completed_step_ids)
        self.assertEqual(report.active_step_id, "takeoff_briefing")

    def test_workflow_gate_blocks_until_required_steps_complete(self):
        engine = SopWorkflowEngine()
        engine.state.stage_id = "before_takeoff"
        report = engine.infer_report(FakeSituation("ground_hold"), make_snapshot(flaps_ratio=0.2))
        violations = engine.check_action("set_throttle", report)
        self.assertTrue(any("Trim set" in item for item in violations))
        self.assertTrue(any("Runway and takeoff clearance" in item for item in violations))

        self.assertTrue(engine.confirm_step("trim_set", stage_id="before_takeoff"))
        self.assertTrue(engine.confirm_step("runway_clearance_confirmed", stage_id="before_takeoff"))
        report = engine.infer_report(FakeSituation("ground_hold"), make_snapshot(flaps_ratio=0.2))
        self.assertEqual(engine.check_action("set_throttle", report), [])

    def test_missing_workflow_uses_default_with_warning(self):
        with tempfile.TemporaryDirectory() as td:
            workflow = load_sop_workflow(pathlib.Path(td))
            self.assertTrue(workflow.warnings)
            self.assertTrue(workflow.stages)

    def test_invalid_workflow_uses_default(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "sop_workflow.json"
            path.write_text("{not-json", encoding="utf-8")
            workflow = load_sop_workflow(pathlib.Path(td))
            self.assertTrue(workflow.warnings)
            self.assertTrue(workflow.stages)


if __name__ == "__main__":
    unittest.main()
