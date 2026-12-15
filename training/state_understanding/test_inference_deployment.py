"""Focused CPU checks; no model downloads or CUDA required."""
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import benchmark_inference
import run


class InferenceDeploymentTest(unittest.TestCase):
    def test_adapter_precision_and_merge(self):
        class Adapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                self.block = torch.nn.Module()
                self.block.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 1)})
                self.block.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 2)})
                self.merge_and_unload = Mock(return_value=self.base)

        base = SimpleNamespace(config=SimpleNamespace(_commit_hash=None))
        adapted = Adapter()
        fake_peft = SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock(return_value=adapted)))
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "cuda_model", return_value=base), \
                patch.dict(sys.modules, {"peft": fake_peft}):
            result = run.inference_model("model", "main", "nf4", directory)
            self.assertIs(result, adapted)
            self.assertEqual(adapted.block.lora_A["default"].weight.dtype, torch.float32)
            fake_peft.PeftModel.from_pretrained.assert_called_with(base, directory, is_trainable=False)
            result = run.inference_model("model", "main", "none", directory, "bf16", True)
            self.assertIs(result, adapted.base)
            self.assertEqual(adapted.block.lora_A["default"].weight.dtype, torch.bfloat16)
            self.assertEqual(adapted.block.lora_B["default"].weight.dtype, torch.bfloat16)
            self.assertEqual(adapted.base.weight.dtype, torch.bfloat16)
            adapted.merge_and_unload.assert_called_once_with(safe_merge=True)
            with self.assertRaisesRegex(ValueError, "not an NF4 base"):
                run.inference_model("model", "main", "nf4", directory, "bf16", True)

    def test_fixed_cases_use_prompt_lengths_not_answers(self):
        pairs = [({"prompt": [{"content": '{"question":"Q"}'}], "tokens": list(range(n))},
                  {"task": "current", "id": str(n), "session_id": "session", "expected": {"value": 100 - n}})
                 for n in [9, 2, 5]]
        with patch.object(benchmark_inference, "prompt_ids", side_effect=lambda _, r, t: r["tokens"]):
            cases = benchmark_inference.select_cases(pairs, None, ["current"])
        self.assertEqual([c["id"] for c in cases], ["5"])
        self.assertEqual(cases[0]["input_ids"], list(range(5)))


if __name__ == "__main__":
    unittest.main()
