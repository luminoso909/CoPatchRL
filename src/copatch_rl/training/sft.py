"""Train the Main LoRA on independently recorded decision turns."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from peft import PeftModel
from torch.nn import functional
from torch.optim import Optimizer

from copatch_rl.contracts import MainGeneration
from copatch_rl.training.model_setup import validate_optimizer

IGNORE_INDEX = -100


@dataclass(frozen=True)
class SFTDecision:
    """The exact prefix and target tokens for one Teacher Main decision."""

    input_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    loss_mask: tuple[bool, ...]


def main_supervision(
    decision: SFTDecision | MainGeneration,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return causal input IDs and labels for a single Main decision."""
    if not decision.input_ids or not decision.generated_ids:
        raise ValueError("SFT decision requires a nonempty prefix and completion")

    input_ids = decision.input_ids + decision.generated_ids
    if any(type(token) is not int or token < 0 for token in input_ids):
        raise ValueError("SFT token IDs must be nonnegative integers")
    if any(type(include) is not bool for include in decision.loss_mask):
        raise ValueError("SFT loss mask must contain booleans")
    if len(decision.generated_ids) != len(decision.loss_mask):
        raise ValueError("SFT completion and loss mask must have the same length")
    if not any(decision.loss_mask):
        raise ValueError("SFT decision has no supervised Main tokens")

    target_labels = tuple(
        token if include else IGNORE_INDEX
        for token, include in zip(decision.generated_ids, decision.loss_mask, strict=True)
    )
    labels = (IGNORE_INDEX,) * len(decision.input_ids) + target_labels
    return input_ids, labels


def sft_step(
    model: PeftModel,
    optimizer: Optimizer,
    generations: Sequence[SFTDecision | MainGeneration],
) -> float:
    """Update only Main LoRA once using the mean over all supervised tokens."""
    parameters = validate_optimizer(model, optimizer)
    rows = [main_supervision(generation) for generation in generations]
    if not rows:
        raise ValueError("SFT step requires at least one Main decision")
    token_count = sum(sum(label != IGNORE_INDEX for label in labels) for _, labels in rows)
    input_device = model.get_input_embeddings().weight.device

    was_training = model.training
    model.train()
    optimizer.zero_grad(set_to_none=True)
    mean_loss = 0.0
    try:
        for input_ids, labels in rows:
            inputs = torch.tensor([input_ids], dtype=torch.long, device=input_device)
            logits = model(input_ids=inputs, use_cache=False).logits
            shifted_labels = torch.tensor(labels[1:], dtype=torch.long, device=logits.device)
            supervised = shifted_labels != IGNORE_INDEX
            loss = (
                functional.cross_entropy(
                    logits[0, :-1][supervised].float(), shifted_labels[supervised], reduction="sum"
                )
                / token_count
            )
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError("nonfinite Main SFT loss")
            mean_loss += loss_value
            loss.backward()

        gradients = [param.grad for param in parameters if param.grad is not None]
        if not gradients or not all(
            torch.isfinite(gradient).all().item() for gradient in gradients
        ):
            raise FloatingPointError("missing or nonfinite Main SFT gradients")
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(was_training)

    return mean_loss
