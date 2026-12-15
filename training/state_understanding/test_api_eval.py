"""One focused check for API requests, scoring and failure accounting."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from openai import APITimeoutError
import httpx

from evaluate_api import evaluate_one


class ApiEvaluationTest(unittest.TestCase):
    def test_request_and_timeout_accounting(self):
        expected = {"status": "known", "answer": "Current altitude is 1500 ft.",
                    "facts": {"field": "altitude_ft", "value": 1500, "unit": "ft"}}
        row = {"prompt": [{"role": "system", "content": "Use evidence."},
                          {"role": "user", "content": '{"question":"Current altitude?"}'}]}
        meta = {"id": "case", "split_row": 0, "session_id": "session", "task": "current", "expected": expected}
        response = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(expected)))],
            usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}),
            model="test-model")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=response))))
        result = evaluate_one(client, "test-model", row, meta, 384, {})
        self.assertTrue(result["score"]["correct"])
        self.assertEqual(result["generated_tokens"], 20)
        request = client.chat.completions.create.call_args.kwargs
        self.assertNotIn("expected", json.dumps(request["messages"]))
        self.assertNotIn("1500", json.dumps(request["messages"]))
        self.assertEqual(request["temperature"], 0)
        client.chat.completions.create.side_effect = APITimeoutError(request=httpx.Request("POST", "https://example.invalid"))
        failed = evaluate_one(client, "test-model", row, meta, 384, {})
        self.assertFalse(failed["api"]["ok"])
        self.assertFalse(failed["score"]["correct"])
        self.assertEqual(failed["api"]["error_type"], "APITimeoutError")


if __name__ == "__main__":
    unittest.main()
