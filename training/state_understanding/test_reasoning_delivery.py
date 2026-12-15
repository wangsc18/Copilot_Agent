"""One focused Responses transport/schema/scorer check with no real API call."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from evaluate_api import evaluate_one
from reasoning_protocol import response_schema


class ReasoningDeliveryTest(unittest.TestCase):
    def test_responses_preserves_prompt_schema_and_score(self):
        expected = {"status": "known", "answer": "label-only-answer",
                    "facts": {"assessment_scope": "constructed_goal",
                              "hypothesis_support": "explicit_goal_conflicts", "observed_match": "consistent"}}
        row = {"prompt": [{"role": "system", "content": "placeholder"},
                          {"role": "user", "content": json.dumps({"question": "Assess the hypothesis.",
                            "scenario_goal": {"field": "altitude_ft", "target": 1800, "source": "constructed_not_recorded"},
                            "candidate_intent": {"field": "altitude_ft", "direction": "decrease"}})}]}
        meta = {"id": "case", "split_row": 0, "session_id": "session", "task": "intent_understanding", "expected": expected}
        response = SimpleNamespace(output_text=json.dumps(expected), status="completed", incomplete_details=None,
                                   model="test-model", output=[], usage=SimpleNamespace(model_dump=lambda: {
                                       "input_tokens": 100, "output_tokens": 40, "total_tokens": 140}))
        create = Mock(return_value=response)
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        result = evaluate_one(client, "test-model", row, meta, 768,
                              {"reasoning": {"effort": "none"}}, transport="responses")
        self.assertTrue(result["api"]["ok"])
        self.assertTrue(result["score"]["correct"])
        self.assertEqual(result["generated_tokens"], 40)
        request = create.call_args.kwargs
        self.assertEqual(request["text"]["format"]["schema"], response_schema("intent_understanding"))
        self.assertEqual(request["max_output_tokens"], 768)
        self.assertEqual(request["reasoning"], {"effort": "none"})
        self.assertFalse(request["store"])
        self.assertEqual(json.loads(request["input"][-1]["content"]), json.loads(row["prompt"][-1]["content"]))
        self.assertNotIn("label-only-answer", json.dumps(request))


if __name__ == "__main__":
    unittest.main()
