"""Persist Main LoRA training state at complete optimizer-update boundaries."""

from __future__ import annotations

import os
import pickle
import random
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from peft import PeftModel
from pydantic import BaseModel, ConfigDict, JsonValue, NonNegativeInt, ValidationError
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from copatch_rl.training.model_setup import (
    reference_weights_digest,
    trainable_main_parameters,
    validate_optimizer,
)

_CHECKPOINT_VERSION = 2


class CheckpointError(RuntimeError):
    """A training checkpoint could not be saved or restored."""


class CheckpointState(BaseModel):
    """Progress and caller-owned sampler state after the last complete update."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    global_step: NonNegativeInt
    sampler_state: dict[str, JsonValue]


def _checked_identity(identity: Mapping[str, str]) -> dict[str, str]:
    if not identity or any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(value, str)
        or not value.strip()
        for key, value in identity.items()
    ):
        raise CheckpointError("checkpoint identity must contain nonempty string keys and values")
    return dict(identity)


def _adapter_layout(
    model: PeftModel, optimizer: Optimizer
) -> tuple[dict[str, nn.Parameter], list[list[str]]]:
    try:
        trainable = {id(parameter) for parameter in validate_optimizer(model, optimizer)}
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if id(parameter) in trainable
    }
    names = {id(parameter): name for name, parameter in parameters.items()}
    groups = [
        [names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups
    ]
    return parameters, groups


def _adapter_snapshot(parameters: Mapping[str, nn.Parameter]) -> dict[str, Tensor]:
    return {
        name: parameter.detach().to(device="cpu", copy=True)
        for name, parameter in parameters.items()
    }


def _restore_adapter(parameters: Mapping[str, nn.Parameter], tensors: Mapping[str, Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(tensors[name])


def _implementation(value: object) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _rng_states(model: nn.Module) -> dict[str, Tensor]:
    states = {"cpu": torch.get_rng_state()}
    devices = {parameter.device for parameter in model.parameters()}
    for device in sorted(devices, key=str):
        if device.type == "cuda":
            states[str(device)] = torch.cuda.get_rng_state(device)
        elif device.type == "mps":
            states["mps"] = torch.mps.get_rng_state()
        elif device.type != "cpu":
            raise CheckpointError(f"unsupported checkpoint RNG device: {device}")
    return states


def _validate_rng_states(saved: object, expected: Mapping[str, Tensor]) -> None:
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise CheckpointError("checkpoint RNG devices do not match the current model")
    for device, tensor in saved.items():
        if (
            not isinstance(tensor, Tensor)
            or tensor.dtype != torch.uint8
            or tensor.layout != torch.strided
            or tensor.shape != expected[device].shape
        ):
            raise CheckpointError(f"invalid RNG state for device {device}")
    torch.Generator().set_state(saved["cpu"])


def _restore_torch_rng(states: Mapping[str, Tensor]) -> None:
    for device, state in states.items():
        if device == "cpu":
            torch.set_rng_state(state)
        elif device == "mps":
            torch.mps.set_rng_state(state)
        else:
            torch.cuda.set_rng_state(state, device=device)


def save_checkpoint(
    path: Path,
    model: PeftModel,
    optimizer: Optimizer,
    *,
    identity: Mapping[str, str],
    state: CheckpointState,
    scheduler: LRScheduler | None = None,
) -> None:
    """Atomically write a trusted local checkpoint including frozen pi_ref digest."""
    checkpoint_identity = _checked_identity(identity)
    parameters, groups = _adapter_layout(model, optimizer)
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise CheckpointError("scheduler is bound to a different optimizer")
    payload = {
        "schema_version": _CHECKPOINT_VERSION,
        "identity": checkpoint_identity,
        "reference_digest": reference_weights_digest(model),
        "progress": state.model_dump(mode="json"),
        "adapter": _adapter_snapshot(parameters),
        "optimizer_type": _implementation(optimizer),
        "optimizer_groups": groups,
        "optimizer": optimizer.state_dict(),
        "scheduler_type": _implementation(scheduler) if scheduler is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "python_rng": random.getstate(),
        "torch_rng": _rng_states(model),
    }
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            torch.save(payload, output)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    except (OSError, TypeError, pickle.PicklingError, RuntimeError, ValueError) as exc:
        raise CheckpointError(f"could not save checkpoint at {path}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (
        OSError,
        EOFError,
        IndexError,
        TypeError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise CheckpointError(f"could not read checkpoint at {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != _CHECKPOINT_VERSION:
        raise CheckpointError("unsupported training checkpoint format")
    return payload


def _checked_adapter(
    payload: Mapping[str, Any], parameters: Mapping[str, nn.Parameter]
) -> dict[str, Tensor]:
    adapter = payload.get("adapter")
    if not isinstance(adapter, dict) or adapter.keys() != parameters.keys():
        raise CheckpointError("checkpoint and model have different Main LoRA parameters")
    for name, parameter in parameters.items():
        saved = adapter[name]
        if (
            not isinstance(saved, Tensor)
            or saved.layout != parameter.layout
            or saved.shape != parameter.shape
            or saved.dtype != parameter.dtype
        ):
            raise CheckpointError(f"checkpoint tensor has incompatible geometry or dtype: {name}")
    return adapter


def load_main_adapter(
    path: Path,
    model: PeftModel,
    *,
    identity: Mapping[str, str],
) -> None:
    """Restore only Main LoRA weights into a matching frozen base, keeping a fresh optimizer."""
    payload = _read_checkpoint(path)
    if payload.get("identity") != _checked_identity(identity):
        raise CheckpointError("checkpoint identity does not match the source run")
    if payload.get("reference_digest") != reference_weights_digest(model):
        raise CheckpointError("frozen reference base weights do not match checkpoint")
    trainable = {id(parameter) for parameter in trainable_main_parameters(model)}
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if id(parameter) in trainable
    }
    adapter = _checked_adapter(payload, parameters)
    previous = _adapter_snapshot(parameters)
    try:
        _restore_adapter(parameters, adapter)
    except RuntimeError as exc:
        _restore_adapter(parameters, previous)
        raise CheckpointError(f"could not restore the Main adapter from {path}") from exc


def load_checkpoint(
    path: Path,
    model: PeftModel,
    optimizer: Optimizer,
    *,
    identity: Mapping[str, str],
    scheduler: LRScheduler | None = None,
) -> CheckpointState:
    """Resume training using the exact model identity, frozen pi_ref, LoRA, optimizer, and RNG."""
    checkpoint_identity = _checked_identity(identity)
    payload = _read_checkpoint(path)
    if payload.get("identity") != checkpoint_identity:
        raise CheckpointError("checkpoint identity does not match the current run")
    if payload.get("reference_digest") != reference_weights_digest(model):
        raise CheckpointError("frozen reference base weights do not match checkpoint")
    parameters, groups = _adapter_layout(model, optimizer)
    adapter = _checked_adapter(payload, parameters)

    if payload.get("optimizer_type") != _implementation(optimizer):
        raise CheckpointError("checkpoint optimizer implementation does not match")
    if payload.get("optimizer_groups") != groups:
        raise CheckpointError("checkpoint optimizer parameter order does not match")
    scheduler_type = _implementation(scheduler) if scheduler is not None else None
    if payload.get("scheduler_type") != scheduler_type:
        raise CheckpointError("checkpoint scheduler implementation does not match")
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise CheckpointError("scheduler is bound to a different optimizer")

    optimizer_state = payload.get("optimizer")
    if (
        not isinstance(optimizer_state, dict)
        or not isinstance(optimizer_state.get("state"), dict)
        or not isinstance(optimizer_state.get("param_groups"), list)
    ):
        raise CheckpointError("invalid checkpoint optimizer state")
    scheduler_state = payload.get("scheduler")
    if scheduler is not None and not isinstance(scheduler_state, dict):
        raise CheckpointError("invalid checkpoint scheduler state")

    previous_torch_rng = _rng_states(model)
    try:
        progress = CheckpointState.model_validate(payload["progress"])
        random.Random().setstate(payload["python_rng"])
        _validate_rng_states(payload["torch_rng"], previous_torch_rng)
    except (KeyError, TypeError, RuntimeError, ValueError, ValidationError) as exc:
        raise CheckpointError("invalid checkpoint progress or RNG state") from exc

    previous_python_rng = random.getstate()
    previous_adapter = _adapter_snapshot(parameters)
    previous_optimizer = optimizer.state_dict()
    previous_scheduler = deepcopy(scheduler.state_dict()) if scheduler is not None else None
    try:
        optimizer.load_state_dict(optimizer_state)
        if scheduler is not None:
            scheduler.load_state_dict(scheduler_state)
        _restore_adapter(parameters, adapter)
        random.setstate(payload["python_rng"])
        _restore_torch_rng(payload["torch_rng"])
    except Exception as exc:
        try:
            optimizer.load_state_dict(previous_optimizer)
            if scheduler is not None:
                scheduler.load_state_dict(previous_scheduler)
            _restore_adapter(parameters, previous_adapter)
            random.setstate(previous_python_rng)
            _restore_torch_rng(previous_torch_rng)
        except Exception as rollback_error:
            raise CheckpointError(
                f"checkpoint restore and rollback failed at {path}"
            ) from rollback_error
        raise CheckpointError(f"could not restore checkpoint from {path}") from exc
    return progress
