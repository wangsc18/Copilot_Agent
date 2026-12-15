"""Small CPU-only checks; no model download or inference."""
import json
import unittest

from common import encode_example, prompt_messages, score_response, summarize_predictions
from protocol import temporal_pattern, complete_label


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return [1, 2, 3, 4]

    def encode(self, content, **kwargs):
        assert kwargs == dict(add_special_tokens=False)
        return [5, 6]


class WorkflowTest(unittest.TestCase):
    def test_v2_format_is_separate_from_facts_and_prose(self):
        expected = {"status": "known", "answer": "当前俯仰角为2度。",
                    "facts": {"field": "pitch_deg", "value": 2, "unit": "deg"}}
        nested = {**expected, "facts": {"pitch_deg": {"value": 2, "unit": "deg"}}}
        scored = score_response(json.dumps(nested), expected, "current")
        self.assertTrue(scored["facts_correct"])
        self.assertFalse(scored["format_valid"])
        extra = {**expected, "facts": {**expected["facts"], "current_value": 2}}
        scored = score_response(json.dumps(extra), expected, "current")
        self.assertTrue(scored["facts_correct"])
        self.assertFalse(scored["format_valid"])
        target = {"status": "known", "answer": "当前比目标低1000英尺。",
                  "facts": {"target": 3000, "difference": -1000, "relation": "below", "unit": "ft"}}
        contradictory = {**target, "answer": "当前比目标高，差为-1000英尺。"}
        scored = score_response(json.dumps(contradictory), target, "target_gap")
        self.assertTrue(scored["facts_correct"])
        self.assertTrue(scored["prose_conflict"])
        self.assertFalse(scored["correct"])
        nav = {"status": "unknown", "answer": "无法确认信号有效。",
               "facts": {"receiver": "nav1", "signal_valid": None, "lateral_deviation_dots": None}}
        self.assertFalse(score_response(json.dumps(nav), nav, "navigation")["prose_conflict"])

    def test_v2_patterns_and_uniform_missing_labels(self):
        self.assertEqual(temporal_pattern([0, .4, .9], 1), "stable")
        self.assertEqual(temporal_pattern([0, .5, 1.5], 1), "increasing")
        self.assertEqual(temporal_pattern([3, 2, 0], 1), "decreasing")
        self.assertEqual(temporal_pattern([0, 3, 0], 1), "increase_then_decrease")
        self.assertEqual(temporal_pattern([3, 0, 3], 1), "decrease_then_increase")
        self.assertEqual(temporal_pattern([0, 3, 0, 3, 0], 1), "complex")
        unknown = complete_label("net_change", {"status": "unknown", "answer": "地速信息缺失。",
                  "facts": {"field": "ground_speed_kts", "reason": "incomplete_signal"}})
        self.assertEqual(unknown["facts"]["unit"], "kt")
        self.assertIsNone(unknown["facts"]["delta"])
        self.assertTrue(score_response(json.dumps(unknown), unknown, "net_change")["format_valid"])

    def test_mask_and_contract(self):
        row = {"prompt": [{"role": "system", "content": "Read evidence."},
                          {"role": "user", "content": "Question"}],
               "completion": [{"role": "assistant", "content": "Answer"}]}
        sample = encode_example(FakeTokenizer(), row, "current", 7)
        self.assertEqual(sample["input_ids"], [1, 2, 3, 4, 5, 6, 99])
        self.assertEqual(sample["labels"], [-100, -100, -100, -100, 5, 6, 99])
        with self.assertRaises(ValueError):
            encode_example(FakeTokenizer(), row, "current", 6)
        other = {**row, "completion": [{"role": "assistant", "content": "Different gold"}]}
        self.assertEqual(prompt_messages(row, "current"), prompt_messages(other, "current"))
        self.assertEqual(row["prompt"][0]["content"], "Read evidence.")

    def test_facts_errors_and_summary_denominators(self):
        expected = {"status": "known", "answer": "Altitude peak first.", "facts": {
            "order": "altitude_first", "altitude_max_at_s": -12.1, "roll_max_at_s": -2.0}}
        good = score_response(json.dumps(expected), expected, "peak_order")
        wrong = json.loads(json.dumps(expected))
        wrong["facts"]["altitude_max_at_s"] = 12.1
        bad = score_response(json.dumps(wrong), expected, "peak_order")
        self.assertTrue(good["correct"])
        self.assertFalse(bad["correct"])
        self.assertFalse(score_response(json.dumps(expected), expected, "peak_order", truncated=True)["correct"])
        self.assertFalse(score_response('{"status":[]}', expected, "peak_order")["json_valid"])
        unknown = {"status": "unknown", "answer": "Unavailable", "facts": {"field": "airspeed_kts", "value": None, "unit": "kt"}}
        invented = {**unknown, "facts": {**unknown["facts"], "value": 0}}
        self.assertFalse(score_response(json.dumps(invented), unknown, "current")["correct"])
        nav = {"status": "known", "answer": "Invalid", "facts": {"receiver": "nav1", "signal_valid": False, "lateral_deviation_dots": None}}
        nav_wrong = {**nav, "facts": {**nav["facts"], "signal_valid": 0}}
        self.assertFalse(score_response(json.dumps(nav_wrong), nav, "navigation")["correct"])
        predictions = [{"task": "peak_order", "session_id": "test", "expected": expected,
                        "score": score, "latency_s": 1, "generated_tokens": 30} for score in (good, bad)]
        self.assertEqual(summarize_predictions(predictions)["overall"]["correct_rate"], .5)


if __name__ == "__main__":
    unittest.main()
