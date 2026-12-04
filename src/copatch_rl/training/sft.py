"""SFT 5-stage quality sieve and Main-only masked supervised fine-tuning."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from copatch_rl.contracts import DIFFICULTY_NODE_CAP, MainGeneration, SFTSample
from copatch_rl.dag import parse_and_validate_dag

if TYPE_CHECKING:
    from peft import PeftModel
    from torch.optim import Optimizer

IGNORE_INDEX = -100


@dataclass(frozen=True)
class SFTDecision:
    """Exact prefix and target tokens for one teacher Main decision."""

    input_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    loss_mask: tuple[bool, ...]
    weight: float = 1.0


@dataclass(frozen=True)
class SFTFilterReport:
    """Result of running the 5-stage SFT quality sieve (v3 Section 4.2)."""

    kept: tuple[SFTSample, ...]
    rejected_by_stage: dict[str, int]
    audit_sample: tuple[SFTSample, ...]
    real_run_count: int
    synthetic_count: int


def filter_sft_samples(
    samples: Sequence[SFTSample],
    *,
    audit_ratio: float = 0.10,
    audit_seed: int = 42,
) -> SFTFilterReport:
    """Apply the 5-stage SFT quality sieve cleanly separating real_run and synthetic records.

    Stages:
      1. yaml_parse: fenced YAML block parses cleanly.
      2. dag_rules: Schema + 5 hard DAG rules pass given sample turn & prior_roles.
      3. execution_and_dedupe: real_run samples must be officially graded; synthetic samples
         must record score_status='not_executed'; deduplicate by (instance, turn, canonical DAG,
         context hash), preferring real_run over synthetic.
      4. difficulty_cap: per-turn node count |V| <= N_max(difficulty).
      5. manual_audit: deterministic seeded sample (default 10%) for human spot-check.
    """
    if not 0.0 <= audit_ratio <= 1.0:
        raise ValueError("audit_ratio must be in [0, 1]")

    rejected = {
        "yaml_parse": 0,
        "dag_rules": 0,
        "execution_gate": 0,
        "dedupe": 0,
        "difficulty_cap": 0,
    }
    # Process real_run first so duplicates always keep real_run over synthetic.
    ordered = sorted(samples, key=lambda item: 0 if item.source == "real_run" else 1)
    seen_keys: set[tuple[str, int, object, str]] = set()
    kept: list[SFTSample] = []

    for sample in ordered:
        validation = parse_and_validate_dag(
            sample.target_output,
            turn=sample.turn,
            prior_roles=sample.prior_roles,
        )
        if not validation.yaml_parsed:
            rejected["yaml_parse"] += 1
            continue
        if not validation.dag_valid or validation.dag is None:
            rejected["dag_rules"] += 1
            continue

        if sample.source == "real_run":
            if sample.grade is None or sample.grade.status != "GRADED":
                rejected["execution_gate"] += 1
                continue
        else:
            if sample.grade is not None or sample.score_status != "not_executed":
                rejected["execution_gate"] += 1
                continue

        ctx_hash = hashlib.sha256(sample.visible_context.encode("utf-8")).hexdigest()
        dedupe_key = (
            sample.instance_id,
            sample.turn,
            validation.dag.canonical_signature(),
            ctx_hash,
        )
        if dedupe_key in seen_keys:
            rejected["dedupe"] += 1
            continue

        n_max = DIFFICULTY_NODE_CAP[sample.difficulty]
        if validation.dag.num_nodes > n_max:
            rejected["difficulty_cap"] += 1
            continue

        seen_keys.add(dedupe_key)
        kept.append(sample)

    audit_count = math.ceil(len(kept) * audit_ratio) if kept and audit_ratio > 0 else 0
    rng = random.Random(audit_seed)
    audit_indices = sorted(rng.sample(range(len(kept)), audit_count)) if audit_count else []
    audit_sample = tuple(kept[idx] for idx in audit_indices)

    real_count = sum(1 for item in kept if item.source == "real_run")
    synthetic_count = len(kept) - real_count
    return SFTFilterReport(
        kept=tuple(kept),
        rejected_by_stage=rejected,
        audit_sample=audit_sample,
        real_run_count=real_count,
        synthetic_count=synthetic_count,
    )


def main_supervision(
    decision: SFTDecision | MainGeneration,
) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    """Return causal input IDs, masked labels, and positive weight for one Main decision."""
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

    weight = float(decision.weight) if isinstance(decision, SFTDecision) else 1.0
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("SFT decision weight must be finite and positive")

    target_labels = tuple(
        token if include else IGNORE_INDEX
        for token, include in zip(decision.generated_ids, decision.loss_mask, strict=True)
    )
    labels = (IGNORE_INDEX,) * len(decision.input_ids) + target_labels
    return input_ids, labels, weight


def sft_step(
    model: PeftModel,
    optimizer: Optimizer,
    generations: Sequence[SFTDecision | MainGeneration],
) -> float:
    """Update only Main LoRA once using weighted mean CE over supervised Main tokens."""
    import torch
    from torch.nn import functional

    from copatch_rl.training.model_setup import validate_optimizer

    parameters = validate_optimizer(model, optimizer)
    rows = [main_supervision(generation) for generation in generations]
    if not rows:
        raise ValueError("SFT step requires at least one Main decision")
    weighted_tokens = math.fsum(
        weight * sum(label != IGNORE_INDEX for label in labels) for _, labels, weight in rows
    )
    input_device = model.get_input_embeddings().weight.device

    was_training = model.training
    model.train()
    optimizer.zero_grad(set_to_none=True)
    mean_loss = 0.0
    try:
        for input_ids, labels, weight in rows:
            inputs = torch.tensor([input_ids], dtype=torch.long, device=input_device)
            logits = model(input_ids=inputs, use_cache=False).logits
            shifted_labels = torch.tensor(labels[1:], dtype=torch.long, device=logits.device)
            supervised = shifted_labels != IGNORE_INDEX
            loss = (
                weight
                * functional.cross_entropy(
                    logits[0, :-1][supervised].float(), shifted_labels[supervised], reduction="sum"
                )
                / weighted_tokens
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
