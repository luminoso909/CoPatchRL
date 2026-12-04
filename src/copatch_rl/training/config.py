"""Load v3 Main-only post-training and Harness settings without importing tensor libraries."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, NonNegativeInt, PositiveInt

from copatch_rl.contracts import ContractModel, NonEmpty


class ModelSettings(ContractModel):
    base_model: NonEmpty = "Qwen3-1.7B"
    target_modules: tuple[NonEmpty, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    init_seed: NonNegativeInt = 42
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    rank: PositiveInt = 8
    alpha: PositiveInt = 16
    dropout: Annotated[FiniteFloat, Field(ge=0, lt=1)] = 0.0


class SFTSettings(ContractModel):
    learning_rate: Annotated[FiniteFloat, Field(gt=0)] = 1e-4
    real_run_weight: Annotated[FiniteFloat, Field(gt=0)] = 1.0
    synthetic_weight: Annotated[FiniteFloat, Field(gt=0)] = 1.0
    epochs: PositiveInt = 3


class GRPOSettings(ContractModel):
    learning_rate: Annotated[FiniteFloat, Field(gt=0)] = 3e-6
    group_size: Literal[4] = 4
    max_infra_retries: NonNegativeInt = 1
    clip_epsilon: Annotated[FiniteFloat, Field(gt=0, lt=1)] = 0.2
    kl_beta: Annotated[FiniteFloat, Field(ge=0)] = 0.04
    completion_budget: PositiveInt = 2048
    temperature: Annotated[FiniteFloat, Field(gt=0)] = 1.0
    top_p: Literal[1.0] = 1.0
    top_k: Literal[0] = 0
    enable_thinking: Literal[False] = False
    on_policy_tolerance: Annotated[FiniteFloat, Field(gt=0)] = 1e-3
    dev_eval_every_updates: PositiveInt = 20


class InnerStepLimits(ContractModel):
    searcher: PositiveInt = 5
    planner: PositiveInt = 3
    coder: PositiveInt = 6
    reviewer: PositiveInt = 4
    tester: PositiveInt = 4


class HarnessSettings(ContractModel):
    max_turns: Literal[1, 2, 3] = 3
    task_token_budget: PositiveInt = 32768
    task_timeout_s: PositiveInt = 600
    sub_temperature: Literal[0.0] = 0.0
    main_max_tokens: PositiveInt = 512
    sub_max_tokens: PositiveInt = 1536
    inner_step_limits: InnerStepLimits = Field(default_factory=InnerStepLimits)


class TrainingSettings(ContractModel):
    model: ModelSettings = Field(default_factory=ModelSettings)
    sft: SFTSettings = Field(default_factory=SFTSettings)
    grpo: GRPOSettings = Field(default_factory=GRPOSettings)
    harness: HarnessSettings = Field(default_factory=HarnessSettings)


def load_training_settings(path: Path) -> TrainingSettings:
    with path.open("rb") as config:
        return TrainingSettings.model_validate(tomllib.load(config))
