"""Focused HTTP protocol checks; no vLLM install, GPU, or downloads needed."""
import io
import json
import unittest
from unittest.mock import Mock

from deploy_vllm import completion_payload, server_command, stream_completion


class VllmDeploymentTest(unittest.TestCase):
    def test_saved_tokens_and_stream_accounting(self):
        case = {"input_ids": [10, 11, 12]}
        payload = completion_payload(case, {"eos_token_id": [2, 3]}, 1024)
        self.assertIs(payload["prompt"], case["input_ids"])
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["stop_token_ids"], [2, 3])
        self.assertFalse(payload["add_special_tokens"])
        self.assertIn("--no-enable-prefix-caching", server_command("merged", 8008))
        chunks = [
            {"choices": [{"text": "{", "token_ids": [20], "prompt_token_ids": [10, 11, 12]}]},
            {"choices": [{"text": "}", "token_ids": [21, 2], "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 3}},
        ]
        body = b"".join(("data: " + json.dumps(c) + "\n\n").encode() for c in chunks) + b"data: [DONE]\n\n"
        opener = Mock()
        opener.open.return_value = io.BytesIO(body)
        result = stream_completion(opener, "http://127.0.0.1:8008", payload, 10)
        self.assertEqual(result["generated_token_ids"], [20, 21, 2])
        self.assertEqual(result["streamed_text"], "{}")
        self.assertEqual(result["decode_tokens"], 2)
        self.assertTrue(result["prompt_token_ids_verified"])
        self.assertGreater(result["first_token_latency_s"], 0)

    def test_changed_prompt_is_rejected(self):
        payload = completion_payload({"input_ids": [10]}, {}, 1024)
        chunk = {"choices": [{"prompt_token_ids": [99], "token_ids": [20], "text": "{"}]}
        opener = Mock()
        opener.open.return_value = io.BytesIO(("data: " + json.dumps(chunk) + "\n\n").encode())
        with self.assertRaisesRegex(ValueError, "prompt IDs differ"):
            stream_completion(opener, "http://127.0.0.1:8008", payload, 10)


if __name__ == "__main__":
    unittest.main()
