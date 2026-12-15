"""Focused batch selection, paired metrics and omission checks without CUDA."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import compact_partner_protocol as compact
from evaluate_vllm import encode_job, load_full_reference, make_comparison, score_result, selected_pairs


class BatchVllmTest(unittest.TestCase):
    def setUp(self):
        self.context = {"question": "Observe the past window", "history_s": 10,
                        "control_evidence": {"fields": {"roll_input": {"kind": "continuous", "tolerance": .05}},
                                             "coverage_complete": True,
                                             "signals": {"roll_input": {"quality": "valid", "first_change_at_s": -2}}}, "state_evidence": {"fields": {
                            "altitude_ft": {"unit": "ft", "tolerance": 5},
                            "airspeed_kts": {"unit": "kt", "tolerance": 1},
                            "pitch_deg": {"unit": "deg", "tolerance": .5},
                            "roll_deg": {"unit": "deg", "tolerance": 1}}, "signals": {}}}
        self.action = {"status": "known", "answer": "Observed", "facts": {
            "window_s": 10, "changed_controls": [{"control": "roll_input", "delta": .06,
            "first_change_at_s": -2, "net_direction": "increase"}], "command_activity": [], "unavailable_controls": []}}
        states = [("altitude_ft", "ft", 1000, 1001, "small_net_change"),
                  ("airspeed_kts", "kt", 70, 71, "small_net_change"),
                  ("pitch_deg", "deg", 0, 1, "increase"), ("roll_deg", "deg", 1, 0, "small_net_change")]
        self.response = {"status": "known", "answer": "Observed", "facts": {
            "window_s": 10, "changed_controls": ["roll_input"],
            "state_changes": [{"field": f, "unit": u, "start": a, "current": b,
                               "delta": b - a, "net_direction": d} for f, u, a, b, d in states],
            "unavailable_states": []}}
        self.context["state_evidence"]["signals"] = {
            f: {"quality": "valid", "start": a, "current": b} for f, u, a, b, d in states}

    def meta(self, task, expected):
        return {"id": task, "task": task, "session_id": "s", "clip_id": "c", "source_seq": 1,
                "as_of_s": 10, "expected": expected}

    def test_scope_and_effective_protocol(self):
        items = [{"task": t} for t in ("current", "partner_action", "partner_response", "partner_forecast")]
        rows = {s: [{"row": i} for i in range(4)] for s in ("validation", "test")}
        meta = {s: items for s in rows}
        self.assertEqual([m["task"] for _, m in selected_pairs(rows, meta, "validation")], ["partner_action", "partner_response"])
        self.assertEqual([m["task"] for _, m in selected_pairs(rows, meta, "test")], ["current", "partner_action", "partner_response"])

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.options = kwargs
                return [10, 11]

        tokenizer = Tokenizer()
        row = {"prompt": [{"role": "system", "content": "System"},
                          {"role": "user", "content": json.dumps(self.context)}]}
        job = encode_job(tokenizer, row, self.meta("partner_action", self.action), "compact", 100, 20)
        self.assertEqual(job["effective_protocol"], "compact")
        self.assertIsNotNone(job["schema"])
        self.assertFalse(tokenizer.options["enable_thinking"])
        legacy = encode_job(tokenizer, row, self.meta("current", {}), "compact", 100, 20)
        self.assertEqual(legacy["effective_protocol"], "full")
        self.assertIsNone(legacy["schema"])

    def test_missing_airspeed_is_not_silently_filled(self):
        raw = copy.deepcopy(self.response)
        raw["facts"]["state_changes"] = [s for s in raw["facts"]["state_changes"] if s["field"] != "airspeed_kts"]
        result = score_result(json.dumps(raw), self.meta("partner_response", self.response), self.context, "full", False)
        self.assertTrue(result["score"]["format_valid"])
        self.assertFalse(result["score"]["facts_correct"])
        self.assertFalse(result["primitive_facts_correct"])
        self.assertEqual(result["coverage"]["missing_state_values"], ["airspeed_kts"])
        self.assertEqual(result["coverage"]["unexplained_state_omissions"], ["airspeed_kts"])
        self.assertEqual(result["coverage"]["present_state_values"], 3)
        encoded = compact.compact_target(self.response, self.context, "partner_response")
        del encoded["state_changes"]["airspeed_kts"]
        result = score_result(json.dumps(encoded), self.meta("partner_response", self.response), self.context, "compact", False)
        self.assertFalse(result["score"]["format_valid"])
        self.assertFalse(result["score"]["facts_correct"])

    def test_paired_window_comparison(self):
        predictions = []
        for mode in ("full", "compact"):
            for task, expected in (("partner_action", self.action), ("partner_response", self.response)):
                value = copy.deepcopy(expected) if mode == "full" else compact.compact_target(expected, self.context, task)
                if mode == "full" and task == "partner_response":
                    value["facts"]["state_changes"] = [s for s in value["facts"]["state_changes"] if s["field"] != "airspeed_kts"]
                meta = self.meta(task, expected)
                scored = score_result(json.dumps(value), meta, self.context, mode, False)
                predictions.append({**meta, **scored, "mode": mode, "latency_s": 2 if mode == "full" else 1,
                                    "first_token_latency_s": .2, "decode_s": .8, "decode_tokens": 19,
                                    "generated_tokens": 20})
        metrics, comparison = make_comparison(predictions, ("full", "compact"))
        self.assertEqual(metrics["compact"]["observation_windows"]["both_observations_correct"], 1)
        self.assertEqual(metrics["full"]["observation_windows"]["both_observations_correct"], 0)
        self.assertEqual(metrics["full"]["observation_windows"]["serial_latency_s"]["p50"], 4)
        self.assertEqual(comparison["paired"]["improved_ids"], ["partner_response"])
        self.assertEqual(comparison["paired"]["regressed_ids"], [])
        self.assertEqual(metrics["compact"]["model_numeric_fields"]["expected_fields"], 10)
        self.assertEqual(metrics["compact"]["model_numeric_fields"]["correct_fields"], 10)
        source, data = {"max_new_tokens": 20}, {"dataset_version": "fixture"}
        pairs = [(None, self.meta(t, e)) for t, e in (("partner_action", self.action), ("partner_response", self.response))]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            run = {"stage": "validation", "source_config": source, "dataset": data, "vllm_version": "0.17.1",
                   "max_length": 100, "max_new_tokens": 20, "base_partner_prompt_version": compact.BASE_PROMPT_VERSION}
            (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
            (directory / "comparison.json").write_text('{"complete":true}', encoding="utf-8")
            records = [{**p, "effective_protocol": p["mode"]} for p in predictions]
            (directory / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in records), encoding="utf-8")
            reused = load_full_reference(directory, pairs, source, data, "0.17.1", 100)
            self.assertEqual(len(reused), 2)
            self.assertTrue(all(p["mode"] == "full" and "reused_from" in p for p in reused))


if __name__ == "__main__":
    unittest.main()
