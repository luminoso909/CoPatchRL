"""Load Main Qwen3-1.7B, restrict optimization to LoRA, and export dual B3 artifacts."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, get_peft_model_state_dict
from torch import nn
from torch.optim import Optimizer
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from copatch_rl.training.config import TrainingSettings


@dataclass(frozen=True)
class B3Artifacts:
    """Dual Wave-2 SFT artifacts: unmerged LoRA (Wave 3 B2/B3 toggle) + merged base (Wave 4 KL)."""

    sft_lora_dir: Path
    merged_dir: Path
    lora_digest: str
    merged_digest: str


def attach_main_lora(
    base_model: nn.Module,
    *,
    target_modules: Sequence[str],
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> PeftModel:
    """Freeze the Main base and attach one causal-LM LoRA adapter (B zeros -> zero init delta)."""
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


def _lora_adapter_name(parameter_name: str) -> str | None:
    parts = parameter_name.split(".")
    for component, adapter in zip(parts, parts[1:]):
        if component in {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"}:
            return adapter
    return None


def trainable_main_parameters(model: PeftModel) -> tuple[nn.Parameter, ...]:
    """Return the policy LoRA parameters and reject trainable base or reference weights."""
    if not isinstance(model, PeftModel):
        raise ValueError("Main must be a PEFT model")
    adapters = set(model.peft_config)
    dual = adapters == {"default", "b3_ref"}
    if not dual and len(adapters) != 1:
        raise ValueError("Main requires one LoRA adapter or the default/b3_ref pair")
    if not all(isinstance(config, LoraConfig) for config in model.peft_config.values()):
        raise ValueError("Main adapter must use LoRA")

    policy = "default" if dual else next(iter(adapters))
    parameters = []
    for name, param in model.named_parameters():
        is_policy = _lora_adapter_name(name) == policy
        if dual and is_policy and not param.requires_grad:
            raise ValueError(f"policy LoRA parameter is frozen: {name}")
        if param.requires_grad:
            if not is_policy:
                raise ValueError(f"non-policy Main parameter is trainable: {name}")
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


def parameters_digest(named_params: Sequence[tuple[str, nn.Parameter]]) -> str:
    hasher = hashlib.sha256()
    for name, param in sorted(named_params, key=lambda item: item[0]):
        hasher.update(name.encode("utf-8"))
        tensor = param.detach().to(device="cpu", dtype=torch.float32).contiguous()
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()


def reference_weights_digest(model: PeftModel) -> str:
    """Hash the frozen base and, in dual mode, its B3 reference independent of adapter selection."""
    if "b3_ref" in model.peft_config and "default" in model.peft_config:
        frozen = [
            (name, param)
            for name, param in model.named_parameters()
            if _lora_adapter_name(name) != "default"
        ]
    else:
        frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    if not frozen:
        raise ValueError("Model has no frozen reference parameters")
    return parameters_digest(frozen)


def _load_qwen_base(
    model_path: Path,
    dtype: torch.dtype | None,
) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    path = Path(model_path).expanduser().resolve(strict=True)
    local_options = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(path, **local_options)
    if not config.model_type.startswith("qwen"):
        raise ValueError(f"Main snapshot has non-Qwen config: {config.model_type!r}")
    tokenizer = AutoTokenizer.from_pretrained(path, **local_options)
    if not tokenizer.chat_template:
        raise ValueError("Main tokenizer has no chat template")
    base = AutoModelForCausalLM.from_pretrained(
        path,
        config=config,
        dtype=dtype if dtype is not None else "auto",
        use_safetensors=True,
        **local_options,
    )
    return base, tokenizer


def load_main(
    model_path: Path,
    *,
    target_modules: Sequence[str],
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    dtype: torch.dtype | None = None,
) -> tuple[PeftModel, PreTrainedTokenizerBase]:
    """Load a local Qwen base checkpoint and attach a fresh Main LoRA adapter."""
    base, tokenizer = _load_qwen_base(model_path, dtype)
    return attach_main_lora(
        base, target_modules=target_modules, rank=rank, alpha=alpha, dropout=dropout
    ), tokenizer


def prepare_sft_training(
    settings: TrainingSettings,
    base_model_path: Path,
    *,
    device: str = "cpu",
) -> tuple[PeftModel, PreTrainedTokenizerBase, Optimizer]:
    """Initialize B3 SFT training from raw Qwen3-1.7B + fresh Main LoRA."""
    options = settings.model
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.init_seed)
        model, tokenizer = load_main(
            base_model_path,
            target_modules=options.target_modules,
            rank=options.rank,
            alpha=options.alpha,
            dropout=options.dropout,
            dtype=getattr(torch, options.dtype),
        )
    model.to(device=device)
    optimizer = torch.optim.AdamW(trainable_main_parameters(model), lr=settings.sft.learning_rate)
    return model, tokenizer, optimizer


def prepare_grpo_from_b3(
    settings: TrainingSettings,
    b3_merged_path: Path,
    *,
    device: str = "cpu",
) -> tuple[PeftModel, PreTrainedTokenizerBase, Optimizer]:
    """Initialize B4 GRPO serially from sealed b3_merged/ + fresh zero-delta LoRA.

    Keeping b3_merged/ as the frozen base lets `with model.disable_adapter():` serve as
    the frozen reference policy pi_ref (B3) with 0 GB extra VRAM.
    """
    options = settings.model
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.init_seed)
        model, tokenizer = load_main(
            b3_merged_path,
            target_modules=options.target_modules,
            rank=options.rank,
            alpha=options.alpha,
            dropout=options.dropout,
            dtype=getattr(torch, options.dtype),
        )
    model.to(device=device)
    optimizer = torch.optim.AdamW(trainable_main_parameters(model), lr=settings.grpo.learning_rate)
    return model, tokenizer, optimizer


def prepare_grpo_from_b3_lora(
    settings: TrainingSettings,
    base_model_path: Path,
    b3_lora_path: Path,
    *,
    device: str = "cpu",
) -> tuple[PeftModel, PreTrainedTokenizerBase, Optimizer]:
    """Start policy and frozen reference from the same unmerged B3 LoRA on one raw base."""
    path = Path(b3_lora_path).expanduser().resolve(strict=True)
    options = {"local_files_only": True, "torch_device": "cpu"}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings.model.init_seed)
        base, tokenizer = _load_qwen_base(base_model_path, getattr(torch, settings.model.dtype))
        base.requires_grad_(False)
        model = PeftModel.from_pretrained(
            base, path, adapter_name="default", is_trainable=True, **options
        )
        model.load_adapter(path, adapter_name="b3_ref", is_trainable=False, **options)
    model.to(device=device)
    model.set_adapter("default")
    for name, param in model.named_parameters():
        if _lora_adapter_name(name) == "b3_ref":
            param.requires_grad_(False)
            param.grad = None

    policy, reference = (
        get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
        for name in ("default", "b3_ref")
    )
    if policy.keys() != reference.keys() or any(
        not torch.equal(weight, reference[key]) for key, weight in policy.items()
    ):
        raise RuntimeError("B3 policy and reference LoRA weights differ at initialization")

    optimizer = torch.optim.AdamW(trainable_main_parameters(model), lr=settings.grpo.learning_rate)
    return model, tokenizer, optimizer


def export_b3_artifacts(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase | None,
    output_dir: Path,
) -> B3Artifacts:
    """Save both unmerged b3_sft_lora/ (for Wave 3 B2/B3 toggle) and b3_merged/ (for Wave 4 KL)."""
    trainable = {id(p) for p in trainable_main_parameters(model)}
    lora_params = [
        (name, param) for name, param in model.named_parameters() if id(param) in trainable
    ]
    lora_digest = parameters_digest(lora_params)

    output_dir = Path(output_dir).expanduser().resolve()
    sft_lora_dir = output_dir / "b3_sft_lora"
    merged_dir = output_dir / "b3_merged"
    sft_lora_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(sft_lora_dir)

    cloned = copy.deepcopy(model).to(device="cpu")
    merged = cloned.merge_and_unload()
    merged_digest = parameters_digest(list(merged.named_parameters()))
    merged.save_pretrained(merged_dir, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(merged_dir)

    return B3Artifacts(
        sft_lora_dir=sft_lora_dir,
        merged_dir=merged_dir,
        lora_digest=lora_digest,
        merged_digest=merged_digest,
    )


def verify_b3_dual_export(
    base_model_path: Path,
    artifacts: B3Artifacts,
    sample_input_ids: Sequence[int],
    *,
    dtype: torch.dtype = torch.float32,
    tolerance: float = 1e-4,
) -> None:
    """Verify reload parity: b3_sft_lora(OFF)==B2 and b3_sft_lora(ON)==b3_merged."""
    if not sample_input_ids:
        raise ValueError("sample_input_ids must be nonempty")
    local_options = {"local_files_only": True, "trust_remote_code": False}
    inputs = torch.tensor([list(sample_input_ids)], dtype=torch.long)

    raw_b2 = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=dtype, **local_options)
    raw_b2.eval()
    with torch.no_grad():
        logits_b2 = raw_b2(input_ids=inputs, use_cache=False).logits.float()

    base_for_lora = AutoModelForCausalLM.from_pretrained(
        base_model_path, dtype=dtype, **local_options
    )
    peft_b3 = PeftModel.from_pretrained(base_for_lora, artifacts.sft_lora_dir, is_trainable=False)
    peft_b3.eval()
    with torch.no_grad():
        with peft_b3.disable_adapter():
            logits_b2_toggled = peft_b3(input_ids=inputs, use_cache=False).logits.float()
        logits_b3_lora = peft_b3(input_ids=inputs, use_cache=False).logits.float()

    merged_b3 = AutoModelForCausalLM.from_pretrained(
        artifacts.merged_dir, dtype=dtype, **local_options
    )
    merged_b3.eval()
    with torch.no_grad():
        logits_b3_merged = merged_b3(input_ids=inputs, use_cache=False).logits.float()

    if not torch.allclose(logits_b2, logits_b2_toggled, rtol=0.0, atol=tolerance):
        raise RuntimeError("Unmerged b3_sft_lora with disable_adapter() does not match raw B2 base")
    if not torch.allclose(logits_b3_lora, logits_b3_merged, rtol=0.0, atol=tolerance):
        raise RuntimeError("Merged b3_merged logits diverge from unmerged b3_sft_lora logits")
