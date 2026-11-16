"""Read the A-owned training configuration without importing tensor dependencies."""

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, NonNegativeInt, PositiveInt

from copatch_rl.contracts import ContractModel, NonEmpty


class ModelSettings(ContractModel):
    target_modules: tuple[NonEmpty, ...]
    loader: Literal["causal_lm", "image_text_to_text"] = "causal_lm"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    rank: PositiveInt = 8
    alpha: PositiveInt = 16
    dropout: Annotated[FiniteFloat, Field(ge=0, lt=1)] = 0.0


class SFTSettings(ContractModel):
    learning_rate: Annotated[FiniteFloat, Field(gt=0)] = 1e-4


class GRPOSettings(ContractModel):
    learning_rate: Annotated[FiniteFloat, Field(gt=0)] = 5e-6
    group_size: Annotated[int, Field(ge=2)] = 4
    max_infra_retries: NonNegativeInt = 1
    clip_epsilon: Annotated[FiniteFloat, Field(gt=0, lt=1)] = 0.2
    completion_budget: PositiveInt = 4096
    temperature: Annotated[FiniteFloat, Field(gt=0)] = 1.0
    top_p: Literal[1.0] = 1.0


class TrainingSettings(ContractModel):
    model: ModelSettings
    sft: SFTSettings
    grpo: GRPOSettings


def load_training_settings(path: Path) -> TrainingSettings:
    with path.open("rb") as config:
        return TrainingSettings.model_validate(tomllib.load(config))
