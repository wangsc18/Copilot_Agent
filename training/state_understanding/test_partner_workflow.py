"""One focused CPU check of the new real-data training/evaluation path."""
import copy
import json
from pathlib import Path
import unittest

from common import encode_example, evaluation_pairs, prompt_messages, score_response, summarize_predictions
from partner_protocol import PROMPT_VERSION, SCHEMAS, STATE_TOLERANCES, validate_observation


class PartnerWorkflowTest(unittest.TestCase):
    def test_forecast_prompt_is_isolated_and_defines_its_own_arithmetic(self):
        row = {"prompt": [{"role": "system", "content": "Legacy command_phase instructions."},
                          {"role": "user", "content": json.dumps({"requested_fields": ["altitude_ft"]})}],
               "completion": [{"role": "assistant", "content": "Unused"}]}
        prompt = prompt_messages(row, "partner_forecast")[0]["content"]
        self.assertNotIn("command_phase", prompt)
        self.assertNotIn("changed_controls", prompt)
        self.assertNotIn("command_activity", prompt)
        self.assertIn("delta=value-state_evidence.signals[field].current", prompt)
        self.assertIn("-tolerance<=delta<=tolerance", prompt)
        self.assertIn("不是本题答案", prompt)

    def test_control_source_constraints_exclude_states_and_axis_command_phases(self):
        context = {"control_evidence": {"fields": {
            "pitch_input": {"kind": "continuous"}, "flap_handle": {"kind": "latched"}}},
            "state_evidence": {"signals": {"pitch_deg": {}, "altitude_ft": {}}}}
        row = {"prompt": [{"role": "system", "content": "Read observations."},
                          {"role": "user", "content": json.dumps(context)}],
               "completion": [{"role": "assistant", "content": "Unused label"}]}
        prompt = prompt_messages(row, "partner_action")[0]["content"]
        allowed = {"changed_controls": ["pitch_input", "flap_handle"], "command_activity": [],
                   "unavailable_controls": ["pitch_input", "flap_handle"]}
        self.assertIn(PROMPT_VERSION, prompt)
        self.assertIn(json.dumps(allowed, ensure_ascii=False), prompt)
        self.assertIn("command_activity必须为[]", prompt)
        self.assertIn("不能给continuous或latched通道生成命令阶段", prompt)
        changed_label = copy.deepcopy(row)
        changed_label["completion"][0]["content"] = "Entirely different answer"
        self.assertEqual(prompt_messages(row, "partner_action"), prompt_messages(changed_label, "partner_action"))

        context["control_evidence"]["fields"]["ap_disconnect_cmd"] = {"kind": "command_phase"}
        row["prompt"][-1]["content"] = json.dumps(context)
        prompt = prompt_messages(row, "partner_action")[0]["content"]
        allowed["command_activity"] = ["ap_disconnect_cmd"]
        allowed["unavailable_controls"].append("ap_disconnect_cmd")
        self.assertIn(json.dumps(allowed, ensure_ascii=False), prompt)
        self.assertNotIn("command_activity必须为[]", prompt)

    def test_real_examples_scoring_causality_and_ablation(self):
        directory = Path(__file__).resolve().parent
        data = directory / "data"
        if not (data / "examples.json").exists():
            data = directory.parents[1] / "outputs/state_understanding/vr_partner_train_v1"
        examples = list(json.loads((data / "examples.json").read_text("utf-8")).values())
        selected = [next(e for e in examples if e["provenance"]["task"] == task) for task in SCHEMAS]
        for item in selected:
            row, meta = item["sample"], item["provenance"]
            context = json.loads(row["prompt"][-1]["content"])
            validate_observation(context, meta)
            scored = score_response(row["completion"][0]["content"], meta["expected"], meta["task"])
            self.assertTrue(scored["facts_correct"], scored)
            self.assertTrue(scored["format_valid"], scored)
            changed_target = copy.deepcopy(row)
            changed_target["completion"][0]["content"] = "Different future target"
            self.assertEqual(prompt_messages(row, meta["task"]), prompt_messages(changed_target, meta["task"]))

        forecast = selected[-1]
        row, meta = forecast["sample"], forecast["provenance"]
        original = json.loads(row["prompt"][-1]["content"])
        ablation = json.loads(prompt_messages(row, meta["task"], "state_only")[-1]["content"])
        self.assertNotIn("control_evidence", ablation)
        self.assertEqual(ablation["state_evidence"], original["state_evidence"])
        self.assertIn("control_evidence", original)
        future = copy.deepcopy(original)
        future["control_evidence"]["last_sample_at_s"] = .01
        with self.assertRaises(ValueError):
            validate_observation(future, meta)

        expected = meta["expected"]
        reordered = copy.deepcopy(expected)
        reordered["facts"]["states"].reverse()
        self.assertTrue(score_response(json.dumps(reordered), expected, meta["task"])["facts_correct"])
        duplicate = copy.deepcopy(expected)
        duplicate["facts"]["states"].append(duplicate["facts"]["states"][0])
        self.assertFalse(score_response(json.dumps(duplicate), expected, meta["task"])["format_valid"])
        self.assertFalse(score_response(json.dumps(duplicate), expected, meta["task"])["facts_correct"])
        wrong = copy.deepcopy(expected)
        state = wrong["facts"]["states"][0]
        error = 10 * STATE_TOLERANCES[state["field"]]
        state["value"] += error
        bad = score_response(json.dumps(wrong), expected, meta["task"])
        self.assertFalse(bad["facts_correct"])
        predictions = []
        for index, raw in enumerate((json.dumps(expected), json.dumps(wrong), "not JSON")):
            predictions.append({"id": str(index), "task": meta["task"], "session_id": meta["session_id"],
                                "expected": expected, "latency_s": 0, "generated_tokens": 0,
                                "score": score_response(raw, expected, meta["task"])})
        metrics = summarize_predictions(predictions)
        key = f"{expected['facts']['horizon_s']:g}s.{state['field']}.all"
        measure = metrics["forecasts_by_horizon_field"][key]
        self.assertEqual(measure["n"], 3)
        self.assertEqual(measure["parsed"], 2)
        self.assertAlmostEqual(measure["mae_parseable_only"], error / 2)
        self.assertAlmostEqual(measure["within_tolerance_rate_all"], 1 / 3)

        class Tokenizer:
            eos_token_id = 9

            def apply_chat_template(self, messages, **kwargs):
                return [1, 2]

            def encode(self, text, **kwargs):
                return [3, 4]

        encoded = encode_example(Tokenizer(), row, meta["task"], 5)
        self.assertEqual(encoded["labels"], [-100, -100, 3, 4, 9])
        with self.assertRaises(ValueError):
            evaluation_pairs({"validation": [row]}, {"validation": [selected[0]["provenance"]]},
                             "validation", input_condition="state_only")


if __name__ == "__main__":
    unittest.main()
