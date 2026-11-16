"""Load a verified local Main model and restrict optimization to its LoRA."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from torch.optim import Optimizer
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from copatch_rl.training.assets import verify_assets
from copatch_rl.training.config import TrainingSettings


def attach_main_lora(
    base_model: nn.Module,
    *,
    target_modules: Sequence[str],
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> PeftModel:
    """Freeze the Main base and attach a single causal-LM LoRA adapter."""
    if isinstance(base_model, PeftModel):
        raise ValueError("Main base must not already have a PEFT adapter")
    if isinstance(target_modules, str) or not target_modules:
        raise ValueError("Main LoRA requires an explicit list of target modules")
    if rank < 1 or alpha < 1 or not 0 <= dropout < 1:
        raise ValueError("Main LoRA requires positive rank/alpha and dropout in [0, 1)")

    module_names = {name for name, _ in base_model.named_modules() if name}
    for target in target_modules:
        if not target or not any(
            name == target or name.endswith(f".{target}") for name in module_names
        ):
            raise ValueError(f"Main LoRA target module not found: {target!r}")

    base_model.requires_grad_(False)
    for param in base_model.parameters():
        param.grad = None
    model = get_peft_model(
        base_model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=list(target_modules),
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            bias="none",
        ),
    )
    trainable_main_parameters(model)
    return model


def trainable_main_parameters(model: PeftModel) -> tuple[nn.Parameter, ...]:
    """Return trainable Main LoRA parameters after checking the frozen base."""
    if not isinstance(model, PeftModel) or len(model.peft_config) != 1:
        raise ValueError("Main must have exactly one PEFT LoRA adapter")
    adapter_name, config = next(iter(model.peft_config.items()))
    if not isinstance(config, LoraConfig):
        raise ValueError("Main adapter must use LoRA")

    lora_components = {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"}
    parameters = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            parts = name.split(".")
            if not any(
                part in lora_components and next_part == adapter_name
                for part, next_part in zip(parts, parts[1:])
            ):
                raise ValueError(f"non-LoRA Main parameter is trainable: {name}")
            parameters.append(param)
    if not parameters:
        raise ValueError("Main has no trainable LoRA parameters")
    return tuple(parameters)


def validate_optimizer(model: PeftModel, optimizer: Optimizer) -> tuple[nn.Parameter, ...]:
    """Require the optimizer to own exactly the trainable Main LoRA parameters."""
    parameters = trainable_main_parameters(model)
    expected = {id(param) for param in parameters}
    actual = [id(param) for group in optimizer.param_groups for param in group["params"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("optimizer must contain exactly the trainable Main LoRA parameters")
    return parameters


def load_verified_main(
    assets_config: Path,
    *,
    target_modules: Sequence[str],
    assets_root: Path | None = None,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    dtype: torch.dtype | None = None,
    loader: Literal["causal_lm", "image_text_to_text"] = "causal_lm",
) -> tuple[PeftModel, PreTrainedTokenizerBase]:
    """Verify the configured Qwen 4B assets, then load using built-in local adapters."""
    loaders = {
        "causal_lm": AutoModelForCausalLM,
        "image_text_to_text": AutoModelForImageTextToText,
    }
    if loader not in loaders:
        raise ValueError(f"unsupported Main model loader: {loader!r}")

    registry = verify_assets(assets_config, root=assets_root, asset_ids=("main_qwen",))
    asset = registry.assets[registry.role_assets["main"]]
    local_options = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(asset.path, **local_options)
    if not config.model_type.startswith("qwen"):
        raise ValueError(f"verified Main snapshot has non-Qwen config: {config.model_type!r}")
    tokenizer = AutoTokenizer.from_pretrained(asset.path, **local_options)
    if not tokenizer.chat_template:
        raise ValueError("verified Main tokenizer has no chat template")
    base = loaders[loader].from_pretrained(
        asset.path,
        config=config,
        dtype=dtype if dtype is not None else "auto",
        use_safetensors=True,
        **local_options,
    )
    return attach_main_lora(
        base, target_modules=target_modules, rank=rank, alpha=alpha, dropout=dropout
    ), tokenizer


def prepare_training(
    settings: TrainingSettings,
    stage: Literal["sft", "grpo"],
    assets_config: Path,
    *,
    assets_root: Path | None = None,
    device: str = "cpu",
) -> tuple[PeftModel, PreTrainedTokenizerBase, Optimizer]:
    """Prepare a verified Main and its optimizer for one training phase."""
    if stage not in ("sft", "grpo"):
        raise ValueError("stage must be sft or grpo")
    options = settings.model
    model, tokenizer = load_verified_main(
        assets_config,
        assets_root=assets_root,
        target_modules=options.target_modules,
        rank=options.rank,
        alpha=options.alpha,
        dropout=options.dropout,
        dtype=getattr(torch, options.dtype),
        loader=options.loader,
    )
    model.to(device=device)
    learning_rate = settings.sft.learning_rate if stage == "sft" else settings.grpo.learning_rate
    optimizer = torch.optim.AdamW(trainable_main_parameters(model), lr=learning_rate)
    return model, tokenizer, optimizer
