"""Project only supervised next-token positions, keeping the full input context."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def prediction_positions(labels):
    # Logit at t predicts label at t+1, including the first answer token and EOS.
    positions = labels[:, 1:].ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError("Batch contains no supervised next-token labels")
    return positions


class CompletionOnlyCollator:
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        batch = self.collator(features)
        batch["logits_to_keep"] = prediction_positions(batch["labels"])
        return batch


def completion_loss(outputs, labels, num_items_in_batch=None):
    """Same masked causal CE, with Trainer's accumulation-window normalization."""
    positions = prediction_positions(labels)
    targets = labels[:, 1:].index_select(1, positions)
    logits = outputs.logits.float()
    if logits.shape[:2] != targets.shape:
        raise ValueError("Model logits do not match the supervised prediction positions")
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=-100, reduction="sum" if num_items_in_batch is not None else "mean")
    if num_items_in_batch is not None:
        loss = loss / torch.as_tensor(num_items_in_batch, device=loss.device)
    return loss
