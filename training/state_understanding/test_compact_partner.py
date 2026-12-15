"""Focused codec/scoring checks; no model or CUDA required."""
import copy
import unittest

import compact_partner_protocol as compact
from probe_partner_compact import assess, request_payload


class CompactPartnerTest(unittest.TestCase):
    def setUp(self):
        self.context = {"history_s": 10, "control_evidence": {"fields": {
            "pitch_input": {"kind": "continuous", "tolerance": .05},
            "trim_cmd": {"kind": "command_phase"}},
            "coverage_complete": True,
            "signals": {"pitch_input": {"quality": "valid", "delta": .04, "first_change_at_s": -3},
                        "trim_cmd": {"quality": "valid"}}},
            "state_evidence": {"fields": {
                "altitude_ft": {"unit": "ft", "tolerance": 5},
                "pitch_deg": {"unit": "deg", "tolerance": .5}},
                "signals": {"altitude_ft": {"quality": "valid", "start": 1000, "current": 1002},
                            "pitch_deg": {"quality": "valid", "start": 1, "current": 2}}}}
        self.action = {"status": "known", "answer": "Observed", "facts": {
            "window_s": 10, "changed_controls": [{"control": "pitch_input", "delta": .04,
            "first_change_at_s": -3, "net_direction": "small_net_change"}],
            "command_activity": [{"control": "trim_cmd", "observed_activity": True,
            "last_phase": "end", "last_nonidle_at_s": -1}], "unavailable_controls": []}}
        self.response = {"status": "known", "answer": "Observed", "facts": {
            "window_s": 10, "changed_controls": ["pitch_input"], "state_changes": [
                {"field": "altitude_ft", "unit": "ft", "start": 1000, "current": 1002,
                 "delta": 2, "net_direction": "small_net_change"},
                {"field": "pitch_deg", "unit": "deg", "start": 1, "current": 2,
                 "delta": 1, "net_direction": "increase"}],
            "unavailable_states": ["airspeed_kts", "roll_deg"]}}

    def test_roundtrip_and_wrong_numbers_are_not_repaired(self):
        for task, expected in [("partner_action", self.action), ("partner_response", self.response)]:
            encoded = compact.compact_target(expected, self.context, task)
            decoded = compact.decode(encoded, self.context, task)
            result = compact.evaluate_facts(decoded, expected, task)
            self.assertTrue(result["factual_score"]["format_valid"])
            self.assertTrue(result["factual_score"]["facts_correct"])
            self.assertTrue(result["primitive_facts_correct"])
        encoded["state_changes"]["altitude_ft"]["current"] = 1102
        decoded = compact.decode(encoded, self.context, "partner_response")
        self.assertEqual(decoded["facts"]["state_changes"][0]["current"], 1102)
        self.assertFalse(compact.evaluate_facts(decoded, self.response, "partner_response")["primitive_facts_correct"])
        old = copy.deepcopy(self.action)
        old["facts"]["changed_controls"][0]["net_direction"] = "increase"
        result = compact.evaluate_facts(old, self.action, "partner_action")
        self.assertFalse(result["factual_score"]["facts_correct"])
        self.assertTrue(result["primitive_facts_correct"])

    def test_joint_brief_marks_intent_as_hypothesis(self):
        a = compact.compact_target(self.action, self.context, "partner_action")
        r = compact.compact_target(self.response, self.context, "partner_response")
        brief = {**a, "state_changes": r["state_changes"],
                 "possible_intent": {"summary": "Possible attitude correction", "evidence": ["control:pitch_input"]},
                 "conditional_effect": None}
        decoded = compact.decode(brief, self.context, "partner_brief")
        self.assertEqual(decoded["hypotheses"]["intent"]["status"], "hypothesis")
        self.assertEqual(decoded["hypotheses"]["effect"]["status"], "not_inferred")
        self.assertTrue(compact.evaluate_facts(decoded["response"], self.response, "partner_response")["factual_score"]["facts_correct"])
        self.assertEqual(decoded["hypotheses"]["intent"]["evidence"][0]["observed"]["delta"], .04)
        brief["changed_controls"][0]["control"] = "invented_control"
        with self.assertRaises(ValueError):
            compact.decode(brief, self.context, "partner_brief")

    def test_reported_placeholder_and_state_substitution_failures(self):
        context = copy.deepcopy(self.context)
        del context["control_evidence"]["fields"]["trim_cmd"]
        schema = compact.response_schema(context, "partner_brief")
        self.assertEqual(schema["properties"]["command_activity"]["maxItems"], 0)
        allowed = schema["properties"]["state_changes"]["properties"]
        self.assertNotIn("heading_true_deg", allowed)
        self.assertNotIn("elevation_m", allowed)
        job = {"mode": "brief", "task": "partner_brief", "input_ids": [1, 2],
               "case": {"structured_schemas": {"partner_brief": schema}}}
        self.assertEqual(request_payload(job, {}, 1024)["structured_outputs"]["json"], schema)
        job["mode"] = "full"
        self.assertNotIn("structured_outputs", request_payload(job, {}, 1024))
        case = {"context": context, "expected": {"partner_action": self.action, "partner_response": self.response}}
        bad = assess('{"changed_controls":["["roll_input"]]}', case, "partner_brief", "brief", False)
        self.assertEqual(bad["error_kind"], "invalid_json")
        unavailable = allowed["airspeed_kts"]
        self.assertEqual(unavailable["required"], ["available"])
        self.assertEqual(unavailable["properties"]["available"]["enum"], [False])
        encoded = compact.compact_target(self.response, context, "partner_response")
        encoded["state_changes"]["airspeed_kts"] = {"available": False, "start": 0, "current": 0}
        with self.assertRaises(ValueError):
            compact.decode(encoded, context, "partner_response")
        context["control_evidence"]["signals"]["pitch_input"]["first_change_at_s"] = None
        self.assertIs(compact.input_contract(context)["controls"]["pitch_input"]["change_event_exists"], False)
        self.assertEqual(compact.response_schema(context, "partner_action")["properties"]["changed_controls"]["maxItems"], 0)
        context["control_evidence"]["signals"]["pitch_input"]["first_change_at_s"] = 0.0
        self.assertIs(compact.input_contract(context)["controls"]["pitch_input"]["change_event_exists"], True)
        eligible = compact.response_schema(context, "partner_action")["properties"]["changed_controls"]["items"]["properties"]["control"]["enum"]
        self.assertEqual(eligible, ["pitch_input"])


if __name__ == "__main__":
    unittest.main()
