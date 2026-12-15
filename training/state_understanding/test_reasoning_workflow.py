"""One focused check of signed attitude, goal contrasts and intent evidence."""
import copy
import json
import unittest

import reasoning_protocol as protocol
from common import prompt_messages, score_response


class ReasoningWorkflowTest(unittest.TestCase):
    def test_observation_goal_and_intent_remain_distinct(self):
        context = {
            "state_evidence": {"fields": {"altitude_ft": {"tolerance": 5}, "roll_deg": {"tolerance": 1}},
                               "signals": {"altitude_ft": {"quality": "valid", "start": 1600, "current": 1540, "delta": -60},
                                           "roll_deg": {"quality": "valid", "start": -15, "current": -5, "delta": 10}}},
            "control_evidence": {"coverage_complete": True, "fields": {"roll_input": {"tolerance": .05}, "throttle_1": {"tolerance": .03}},
                                 "signals": {"roll_input": {"quality": "valid", "first_change_at_s": -3},
                                             "throttle_1": {"quality": "valid", "delta": -.2, "first_change_at_s": -6}}},
            "candidate_intent": {"field": "altitude_ft", "direction": "decrease"},
        }
        situation = protocol.label(context, "situation_understanding")
        self.assertEqual(situation["facts"]["bank_side"], "left_bank")
        self.assertEqual(situation["facts"]["bank_evolution"], "toward_level")
        self.assertEqual(situation["facts"]["airspeed_trend"], "unknown")
        behavior = protocol.label(context, "behavior_understanding")
        self.assertEqual(behavior["facts"]["joint_observation"], "power_reduction_during_descent")
        absent = protocol.label(context, "intent_understanding")
        self.assertEqual(absent["facts"]["hypothesis_support"], "trajectory_consistent_only")
        case = copy.deepcopy(context)
        case["scenario_goal"] = {"field": "altitude_ft", "target": 1500, "source": "constructed_not_recorded"}
        self.assertEqual(protocol.label(case, "intent_understanding")["facts"]["hypothesis_support"], "explicit_goal_supports")
        goal = protocol.label(case, "goal_alignment")
        self.assertEqual(goal["facts"], {"current_relation": "above", "required_change": "decrease", "progress": "distance_reduced", "gap": -40})
        case["scenario_goal"]["target"] = 1800
        conflicting = protocol.label(case, "intent_understanding")
        self.assertEqual(conflicting["facts"]["hypothesis_support"], "explicit_goal_conflicts")
        self.assertEqual(conflicting["facts"]["observed_match"], "consistent")
        row = {"prompt": [{"role": "system", "content": "placeholder"}, {"role": "user", "content": json.dumps(case)}]}
        self.assertEqual(json.loads(prompt_messages(row, "intent_understanding")[-1]["content"]), case)
        self.assertTrue(score_response(json.dumps(conflicting), conflicting, "intent_understanding")["correct"])
        wrong = copy.deepcopy(conflicting)
        wrong["facts"]["hypothesis_support"] = "explicit_goal_supports"
        self.assertFalse(score_response(json.dumps(wrong), conflicting, "intent_understanding")["facts_correct"])
        self.assertEqual(protocol.response_schema("intent_understanding")["properties"]["facts"]["properties"]["hypothesis_support"]["enum"],
                         protocol.SCHEMAS["intent_understanding"]["hypothesis_support"].split("|"))


if __name__ == "__main__":
    unittest.main()
