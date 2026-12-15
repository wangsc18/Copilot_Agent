"""Focused CPU checks of masked causal loss and gradient equivalence."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from completion_loss import CompletionOnlyCollator, completion_loss


class CompletionLossTest(unittest.TestCase):
    def test_loss_and_gradients_match_full_logits(self):
        torch.manual_seed(7)
        # Different answer offsets, right padding, and token 2 as supervised EOS.
        labels = torch.tensor([[-100, -100, -100, -100, 4, 5, 2, -100],
                               [-100, -100, 6, 7, 8, 2, -100, -100]])
        input_ids = torch.arange(16).reshape(2, 8)
        batch = CompletionOnlyCollator(lambda _: {"input_ids": input_ids, "labels": labels})([])
        self.assertIs(batch["input_ids"], input_ids)
        self.assertIs(batch["labels"], labels)
        self.assertEqual(batch["logits_to_keep"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(int(labels.ne(-100).sum()), 7)
        hidden = torch.randn(2, 8, 4, requires_grad=True)
        weight = torch.randn(13, 4, requires_grad=True)
        # A small causal context makes prompt positions contribute to answers.
        context = hidden.cumsum(dim=1)
        full = F.linear(context, weight)
        reference = F.cross_entropy(full[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1))
        reference_grads = torch.autograd.grad(reference, (hidden, weight), retain_graph=True)
        selected = F.linear(context.index_select(1, batch["logits_to_keep"]), weight)
        actual = completion_loss(SimpleNamespace(logits=selected), labels)
        actual_grads = torch.autograd.grad(actual, (hidden, weight))
        torch.testing.assert_close(actual, reference)
        for actual_grad, reference_grad in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual_grad, reference_grad)
        self.assertGreater(float(actual_grads[0][:, 0].abs().sum()), 0)

    def test_accumulated_loss_matches_token_normalized_reference(self):
        torch.manual_seed(11)
        labels = torch.tensor([[-100, -100, -100, 3, 2, -100],
                               [-100, -100, 4, 5, 6, 2]])
        hidden = torch.randn(2, 6, 4, requires_grad=True)
        weight = torch.randn(13, 4, requires_grad=True)
        context = hidden.cumsum(dim=1)
        full = F.linear(context, weight)
        reference = F.cross_entropy(full[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1))
        reference_grads = torch.autograd.grad(reference, (hidden, weight), retain_graph=True)
        token_count = labels.ne(-100).sum()
        losses = []
        for index in range(2):
            micro_labels = labels[index:index + 1]
            batch = CompletionOnlyCollator(lambda _: {"labels": micro_labels})([])
            selected = F.linear(context[index:index + 1, batch["logits_to_keep"]], weight)
            losses.append(completion_loss(SimpleNamespace(logits=selected), micro_labels, token_count))
        actual = sum(losses)
        actual_grads = torch.autograd.grad(actual, (hidden, weight))
        torch.testing.assert_close(actual, reference)
        for actual_grad, reference_grad in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual_grad, reference_grad)


if __name__ == "__main__":
    unittest.main()
