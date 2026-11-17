"""Offline Stage 1 protocol/gradient probes; no optimizer update or benchmark claim.

Run with the environment that has copatch_rl installed. ``--phase all`` runs
Main and Sub sequentially and retains only the actual Main LoRA optimizer
parameters between phases. Standalone Sub probes cannot establish that live
cross-model optimizer boundary and explicitly report it as not run.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ON_POLICY_TOLERANCE = 1e-3
MAIN_PROMPT = (
    "Protocol probe only: before coding, delegate a short plan to implement and test "
    "a function that adds two integers. Phrase the planner's goal concisely."
)
LORA_OPTIONS = {"target_modules": ["q_proj", "v_proj"], "rank": 2, "alpha": 4, "dropout": 0.0}
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Evidence:
    def __init__(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=False)
        self.output = output
        self.started = time.monotonic()
        self.checks: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {
            "schema_version": 1,
            "scope": "stage1_protocol_probe",
            "synthetic_model": False,
            "benchmark_evaluation": False,
            "optimizer_steps": 0,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "checks": self.checks,
        }

    def event(self, name: str, **data: Any) -> None:
        record = {"event": name, "elapsed_seconds": time.monotonic() - self.started, **data}
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
        print(json.dumps(record, allow_nan=False), flush=True)

    def check(self, name: str, passed: bool, **data: Any) -> None:
        record = {"check": name, "status": "pass" if passed else "fail", **data}
        self.checks.append(record)
        self.event("check", **record)
        write_json(self.output / "summary.json", self.summary)

    def failure(self, phase: str, error: BaseException) -> None:
        detail = {"type": type(error).__name__, "message": str(error)}
        (self.output / f"{phase}_exception.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        self.check(f"{phase}.completed", False, error=detail)


def release_device(device: str) -> None:
    import torch

    gc.collect()
    if device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def memory_snapshot(device: str) -> dict[str, int]:
    import torch

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"process_peak_rss_bytes": peak_rss if sys.platform == "darwin" else peak_rss * 1024}
    if device != "mps":
        return result
    torch.mps.synchronize()
    return {
        **result,
        "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
        "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
    }


def asset_registry(root: Path, evidence: Evidence) -> tuple[Path, dict[str, Any]]:
    """Bind the gate to the completed downloader manifests, not an HF cache."""
    manifests: dict[str, Any] = {}
    lines = [
        "[local.role_assets]",
        'main = "main_qwen"',
        'planner = "frozen_sub"',
        'coder = "frozen_sub"',
        'reviewer = "frozen_sub"',
    ]
    for asset_id in ("main_qwen", "frozen_sub"):
        path = root / "checksums" / f"{asset_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["asset_id"] != asset_id:
            raise ValueError("checksum manifest has the wrong asset identity")
        logical = Path(data["logical_path"])
        if logical.is_absolute() or ".." in logical.parts:
            raise ValueError("unsafe asset logical path")
        for item in data["files"]:
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe file path in checksum manifest")
            if (root / logical / relative).stat().st_size != item["size"]:
                raise ValueError(f"asset file size mismatch: {asset_id}/{relative}")
        manifests[asset_id] = data
        lines.extend(["", f"[assets.{asset_id}]"])
        for key in ("logical_path", "model_id", "source", "revision"):
            lines.append(f"{key} = {json.dumps(data[key])}")
        lines.append(f"checksum = {json.dumps(data['sha256'])}")
        if asset_id == "main_qwen":
            lines.extend(['model_family = "Qwen"', 'parameter_target = "4B"'])
        write_json(evidence.output / f"{asset_id}_manifest.json", data)
    config = evidence.output / "assets.toml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    evidence.summary["assets"] = {
        key: {field: value[field] for field in ("model_id", "revision", "sha256", "license")}
        for key, value in manifests.items()
    }
    return config, manifests


def model_details(model: Any, tokenizer: Any, model_path: Path) -> dict[str, Any]:
    counts: dict[str, int] = {}
    devices: dict[str, int] = {}
    for parameter in model.parameters():
        counts[str(parameter.dtype)] = counts.get(str(parameter.dtype), 0) + parameter.numel()
        devices[str(parameter.device)] = devices.get(str(parameter.device), 0) + parameter.numel()
    return {
        "parameter_dtypes": counts,
        "parameter_devices": devices,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_config_sha256": sha256_file(model_path / "tokenizer_config.json"),
        "tokenizer_sha256": sha256_file(model_path / "tokenizer.json"),
        "config": model.config.to_dict(),
    }


def main_phase(args: argparse.Namespace, evidence: Evidence, registry: Path, asset: Any) -> Any:
    import torch
    from peft import PeftModel

    from copatch_rl.contracts import Message, Role, RunConfig, ToolName, TraceContext
    from copatch_rl.models.local_qwen import LocalConfig, LocalModelClient
    from copatch_rl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
    from copatch_rl.training.grpo_adapter import main_logprobs
    from copatch_rl.training.model_setup import (
        load_verified_main,
        trainable_main_parameters,
        validate_optimizer,
    )

    evidence.event("main.load_started")
    model, tokenizer = load_verified_main(
        registry, assets_root=args.assets_root, dtype=getattr(torch, args.dtype), **LORA_OPTIONS
    )
    settings = LocalConfig(
        model_id=asset["model_id"],
        revision=asset["revision"],
        role_group="main",
        model_path=args.assets_root / asset["logical_path"],
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        max_context_tokens=2048,
        timeout=args.timeout,
        do_sample=True,
        temperature=0.7,
        top_p=1.0,
    )
    client = LocalModelClient(settings, model=model, tokenizer=tokenizer)
    model.eval()
    details = model_details(model, tokenizer, Path(settings.model_path))
    write_json(evidence.output / "main_model.json", details)
    evidence.check(
        "main.loaded_device_dtype",
        set(details["parameter_dtypes"]) == {f"torch.{args.dtype}"}
        and all(device.startswith(args.device) for device in details["parameter_devices"]),
        device=args.device,
        dtype=args.dtype,
        **memory_snapshot(args.device),
    )
    optimizer = torch.optim.AdamW(trainable_main_parameters(model), lr=1e-5)
    validate_optimizer(model, optimizer)
    adapter_before = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    trace = TraceContext(
        episode_id="protocol-probe-main",
        session_id="protocol-probe-main",
        main_step=0,
        policy_version="stage1-protocol-probe-no-update",
    )
    run = RunConfig(mode="local", policy_version=trace.policy_version, seed=args.seed)
    evidence.event("main.generation_started")
    response = client.generate(
        Role.MAIN, [Message(role="user", content=MAIN_PROMPT)], [ToolName.CALL_PLANNER], run, trace
    )
    write_json(evidence.output / "main_response.json", response.model_dump(mode="json"))
    write_json(evidence.output / "main_call_metadata.json", client.metadata_for(trace))
    turn = response.main_generation
    if turn is None:
        raise ValueError("real Main response omitted MainGeneration")
    try:
        raw = json.loads(response.text)
    except json.JSONDecodeError:
        raw = None
    evidence.check(
        "main.bare_json_action",
        isinstance(raw, dict)
        and set(raw) == {"tool_name", "arguments"}
        and response.action is not None
        and response.action.tool_name == ToolName.CALL_PLANNER
        and bool(response.action.arguments.get("goal"))
        and response.raw_tool_call == response.text,
        response=response.text,
        stop_reason=response.stop_reason,
    )
    evidence.check(
        "main.raw_generation_alignment",
        len(turn.generated_ids) == len(turn.old_logprobs) == len(turn.loss_mask)
        and all(turn.loss_mask)
        and all(math.isfinite(value) and value <= 0 for value in turn.old_logprobs)
        and tokenizer.decode(turn.generated_ids, skip_special_tokens=True) == response.text
        and turn.generation_params.get("grpo_eligible") is True,
        input_tokens=len(turn.input_ids),
        generated_tokens=len(turn.generated_ids),
        active_tokens=sum(turn.loss_mask),
    )
    evidence.check(
        "main.non_degenerate_logprobs",
        any(value < -1e-6 for value in turn.old_logprobs),
        minimum_old_logprob=min(turn.old_logprobs),
        nonzero_old_logprobs=sum(value < 0 for value in turn.old_logprobs),
    )
    model.eval()
    evidence.event("main.logprob_recompute_started")
    with torch.no_grad():
        recomputed = main_logprobs(model, turn).cpu()
    old = torch.tensor([p for p, keep in zip(turn.old_logprobs, turn.loss_mask) if keep])
    differences = (recomputed - old).abs()
    maximum = float(differences.max())
    write_json(
        evidence.output / "main_logprobs.json",
        {
            "old": old.tolist(),
            "recomputed": recomputed.tolist(),
            "absolute_error": differences.tolist(),
            "max_absolute_error": maximum,
            "atol": ON_POLICY_TOLERANCE,
            "rtol": 0,
        },
    )
    evidence.check(
        "main.same_policy_logprobs",
        torch.allclose(recomputed, old, atol=ON_POLICY_TOLERANCE, rtol=0),
        max_absolute_error=maximum,
        atol=ON_POLICY_TOLERANCE,
        rtol=0,
    )
    evidence.event("main.backward_started", objective="negative_mean_active_logprob_protocol_probe")
    optimizer.zero_grad(set_to_none=True)
    current = main_logprobs(model.eval(), turn)
    differentiable_values = current.detach().cpu()
    gradient_mode_difference = float((differentiable_values - old).abs().max())
    gradient_vs_no_grad_difference = float((differentiable_values - recomputed).abs().max())
    write_json(
        evidence.output / "main_differentiable_logprobs.json",
        {
            "old": old.tolist(),
            "recomputed_with_grad": differentiable_values.tolist(),
            "max_absolute_error": gradient_mode_difference,
            "max_error_vs_no_grad": gradient_vs_no_grad_difference,
            "atol": ON_POLICY_TOLERANCE,
        },
    )
    evidence.check(
        "main.differentiable_same_policy_logprobs",
        torch.allclose(differentiable_values, old, atol=ON_POLICY_TOLERANCE, rtol=0),
        max_absolute_error=gradient_mode_difference,
        max_error_vs_no_grad=gradient_vs_no_grad_difference,
        atol=ON_POLICY_TOLERANCE,
        rtol=0,
    )
    loss = -current.mean()
    if not torch.isfinite(loss):
        raise ValueError("protocol backward loss is nonfinite")
    loss.backward()
    gradients = []
    frozen_grad_names = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad and parameter.grad is not None:
            frozen_grad_names.append(name)
        if parameter.requires_grad:
            grad = parameter.grad
            gradients.append(
                {
                    "name": name,
                    "present": grad is not None,
                    "finite": bool(torch.isfinite(grad).all()) if grad is not None else False,
                    "max_abs": float(grad.detach().abs().max()) if grad is not None else None,
                }
            )
    write_json(evidence.output / "main_gradients.json", gradients)
    evidence.check(
        "main.lora_finite_backward",
        all(row["present"] and row["finite"] for row in gradients)
        and any((row["max_abs"] or 0) > 0 for row in gradients)
        and not frozen_grad_names,
        loss=float(loss.detach()),
        trainable_tensors=len(gradients),
        frozen_parameters_with_grad=frozen_grad_names,
        optimizer_steps=0,
        **memory_snapshot(args.device),
    )
    validate_optimizer(model, optimizer)
    evidence.check("main.optimizer_exact_lora", True, optimizer_state_entries=len(optimizer.state))
    evidence.check(
        "main.no_parameter_update",
        all(
            torch.equal(parameter.detach().cpu(), adapter_before[name])
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ),
    )
    optimizer.zero_grad(set_to_none=True)
    del current, loss
    adapter_dir = evidence.output / "adapter"
    checkpoint_path = evidence.output / "checkpoint.pt"
    identity = {
        "base_model": asset["model_id"],
        "base_revision": asset["revision"],
        "model_sha256": asset["sha256"],
        "tokenizer_sha256": details["tokenizer_sha256"],
        "template_sha256": details["template_sha256"],
        "lora_sha256": json_hash(LORA_OPTIONS),
        "probe_sha256": json_hash(MAIN_PROMPT),
        "config_sha256": json_hash(vars_json(args)),
        "purpose": "stage1_protocol_probe_no_optimizer_step",
    }
    state = CheckpointState(global_step=0, sampler_state={"probe": "protocol", "updates": 0})
    model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
    save_checkpoint(checkpoint_path, model, optimizer, identity=identity, state=state)
    expected_python_rng = random.random()
    expected_cpu_rng = torch.rand(4)
    expected_mps_rng = torch.rand(4, device="mps").cpu() if args.device == "mps" else None
    evidence.event("main.adapter_and_checkpoint_saved", optimizer_steps=0)

    # Reload the on-disk PEFT adapter onto the same verified immutable base.
    # Reusing that base avoids holding two 4B allocations during a protocol gate.
    base = model.unload()
    del client, model, optimizer
    release_device(args.device)
    restored = PeftModel.from_pretrained(
        base, adapter_dir, is_trainable=True, local_files_only=True, autocast_adapter_dtype=False
    )
    restored.to(device=args.device, dtype=getattr(torch, args.dtype))
    restored.eval()
    restored_optimizer = torch.optim.AdamW(trainable_main_parameters(restored), lr=0.125)
    evidence.check(
        "main.peft_adapter_reload_exact",
        all(
            torch.equal(parameter.detach().cpu(), adapter_before[name])
            for name, parameter in restored.named_parameters()
            if parameter.requires_grad
        ),
        base_reload="same_verified_frozen_base",
    )
    # Deliberate small in-memory corruption proves that checkpoint restore copies
    # persisted tensors. It is not an optimizer update and is fully restored.
    with torch.no_grad():
        next(iter(trainable_main_parameters(restored))).add_(0.25)
    random.random()
    torch.rand(4)
    if args.device == "mps":
        torch.rand(4, device="mps")
    restored_state = load_checkpoint(
        checkpoint_path, restored, restored_optimizer, identity=identity
    )
    actual_python_rng = random.random()
    actual_cpu_rng = torch.rand(4)
    actual_mps_rng = torch.rand(4, device="mps").cpu() if args.device == "mps" else None
    python_rng_equal = actual_python_rng == expected_python_rng
    cpu_rng_equal = torch.equal(expected_cpu_rng, actual_cpu_rng)
    mps_rng_equal = torch.equal(expected_mps_rng, actual_mps_rng) if args.device == "mps" else None
    evidence.check(
        "main.checkpoint_reload_exact",
        restored_state == state
        and all(
            torch.equal(parameter.detach().cpu(), adapter_before[name])
            for name, parameter in restored.named_parameters()
            if parameter.requires_grad
        )
        and restored_optimizer.param_groups[0]["lr"] == 1e-5
        and not restored_optimizer.state
        and python_rng_equal
        and cpu_rng_equal
        and (mps_rng_equal if args.device == "mps" else True),
        global_step=restored_state.global_step,
        optimizer_state_entries=len(restored_optimizer.state),
        checkpoint_sha256=sha256_file(checkpoint_path),
        python_rng_equal=python_rng_equal,
        python_rng_expected=expected_python_rng,
        python_rng_actual=actual_python_rng,
        torch_cpu_rng_equal=cpu_rng_equal,
        torch_mps_rng_equal=mps_rng_equal,
    )
    write_json(evidence.output / "checkpoint_identity.json", identity)
    with torch.no_grad():
        restored_logprobs = main_logprobs(restored, turn).cpu()
    reload_difference = float((restored_logprobs - recomputed).abs().max())
    evidence.check(
        "main.reloaded_forward_parity",
        torch.allclose(restored_logprobs, recomputed, atol=ON_POLICY_TOLERANCE, rtol=0),
        max_absolute_error=reload_difference,
        atol=ON_POLICY_TOLERANCE,
    )
    del base, restored
    release_device(args.device)
    evidence.event("main.base_released", **memory_snapshot(args.device))
    return restored_optimizer


def sub_phase(
    args: argparse.Namespace, evidence: Evidence, registry: Path, asset: Any, optimizer: Any
) -> None:
    from copatch_rl.contracts import Message, Role, RunConfig, TraceContext
    from copatch_rl.models.local_qwen import LocalConfig, LocalModelClient
    from copatch_rl.training.assets import verify_assets

    evidence.event("sub.asset_verify_started")
    verify_assets(registry, root=args.assets_root, asset_ids=("frozen_sub",))
    settings = LocalConfig(
        model_id=asset["model_id"],
        revision=asset["revision"],
        role_group="sub",
        model_path=args.assets_root / asset["logical_path"],
        device=args.sub_device,
        dtype=args.sub_dtype,
        max_new_tokens=min(args.max_new_tokens, 48),
        max_context_tokens=1024,
        timeout=args.timeout,
        do_sample=False,
    )
    client = LocalModelClient(settings)
    prompts = {
        Role.PLANNER: "Plan a two-step check of a Python function that adds two integers.",
        Role.CODER: "Write only a Python function add(a, b) that returns their sum.",
        Role.REVIEWER: "Review this function briefly: def add(a, b): return a + b",
    }
    model_identity = None
    for index, (role, prompt) in enumerate(prompts.items()):
        evidence.event("sub.generation_started", role=role.value)
        trace = TraceContext(
            episode_id="protocol-probe-sub",
            session_id=f"protocol-probe-{role.value}",
            main_step=index,
            policy_version="stage1-protocol-probe-frozen",
        )
        response = client.generate(
            role,
            [
                Message(role="system", content=f"You are the {role.value}. Be concise."),
                Message(role="user", content=prompt),
            ],
            [],
            RunConfig(mode="local", policy_version=trace.policy_version, seed=args.seed),
            trace,
        )
        write_json(
            evidence.output / f"sub_{role.value}_response.json", response.model_dump(mode="json")
        )
        write_json(evidence.output / f"sub_{role.value}_metadata.json", client.metadata_for(trace))
        if model_identity is None:
            model_identity = id(client.model)
        frozen = all(
            not parameter.requires_grad and parameter.grad is None
            for parameter in client.model.parameters()
        )
        evidence.check(
            f"sub.{role.value}.real_frozen_response",
            bool(response.text.strip())
            and response.main_generation is None
            and frozen
            and id(client.model) == model_identity,
            response=response.text,
            model_instance_id=id(client.model),
            stop_reason=response.stop_reason,
            elapsed_ms=response.elapsed_ms,
        )
        if optimizer is not None:
            client.assert_optimizer_excludes(optimizer)
            evidence.check(f"sub.{role.value}.main_optimizer_excludes_sub", True)
        else:
            evidence.check(
                f"sub.{role.value}.main_optimizer_excludes_sub",
                False,
                reason="not_run: use --phase all for the actual Main optimizer",
            )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        settings.model_path, local_files_only=True, trust_remote_code=False
    )
    details = model_details(client.model, tokenizer, Path(settings.model_path))
    write_json(evidence.output / "sub_model.json", details)
    evidence.check(
        "sub.loaded_device_dtype",
        set(details["parameter_dtypes"]) == {f"torch.{args.sub_dtype}"}
        and all(device.startswith(args.sub_device) for device in details["parameter_devices"]),
        device=args.sub_device,
        dtype=args.sub_dtype,
    )
    evidence.event("sub.completed", **memory_snapshot(args.sub_device))


def vars_json(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--phase", choices=("all", "main", "sub"), default="all")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--sub-device", choices=("cpu", "mps"), help="Defaults to Main device")
    parser.add_argument(
        "--sub-dtype", choices=("float32", "bfloat16"), help="Defaults to Main dtype"
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-model-call seconds")
    args = parser.parse_args()
    args.sub_device = args.sub_device or args.device
    args.sub_dtype = args.sub_dtype or args.dtype
    if args.max_new_tokens <= 0 or args.max_new_tokens > 256 or args.timeout <= 0:
        parser.error("Require 1..256 output tokens and a positive timeout")
    if args.cpu_threads <= 0:
        parser.error("Require a positive CPU thread count")
    os.environ.update(OFFLINE_ENV)
    evidence = Evidence(args.output_dir)
    evidence.summary["arguments"] = vars_json(args)
    evidence.summary["offline_environment"] = dict(OFFLINE_ENV)
    evidence.summary["command"] = [sys.executable, *sys.argv]
    evidence.summary["on_policy_tolerance"] = ON_POLICY_TOLERANCE
    evidence.summary["lora_options"] = LORA_OPTIONS
    evidence.summary["script_sha256"] = sha256_file(Path(__file__))
    (evidence.output / "executed_preflight_models.py").write_text(
        Path(__file__).read_text(encoding="utf-8"), encoding="utf-8"
    )
    optimizer = None
    try:
        import torch

        from copatch_rl.models import local_qwen
        from copatch_rl.training import checkpoint, grpo_adapter, model_setup

        evidence.summary["runtime"] = {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "peft", "safetensors", "tokenizers")
            },
            "module_files": {
                module.__name__: {
                    "path": module.__file__,
                    "sha256": sha256_file(Path(module.__file__)),
                }
                for module in (local_qwen, checkpoint, grpo_adapter, model_setup)
            },
        }
        evidence.summary["mps_memory_settings"] = {
            "high_watermark_ratio": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
            "low_watermark_ratio": os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO"),
            "recommended_max_bytes": (
                torch.mps.recommended_max_memory()
                if "mps" in {args.device, args.sub_device}
                else None
            ),
        }
        if "mps" in {args.device, args.sub_device} and not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS is unavailable; no silent device fallback")
        torch.set_num_threads(args.cpu_threads)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        registry, manifests = asset_registry(args.assets_root, evidence)
        evidence.event("gate.started", phase=args.phase, **memory_snapshot(args.device))
        if args.phase in ("all", "main"):
            try:
                optimizer = main_phase(args, evidence, registry, manifests["main_qwen"])
            except (Exception, KeyboardInterrupt) as error:
                evidence.failure("main", error)
                if isinstance(error, KeyboardInterrupt):
                    raise
            release_device(args.device)
        if args.phase in ("all", "sub"):
            try:
                sub_phase(args, evidence, registry, manifests["frozen_sub"], optimizer)
            except (Exception, KeyboardInterrupt) as error:
                evidence.failure("sub", error)
                if isinstance(error, KeyboardInterrupt):
                    raise
    except (Exception, KeyboardInterrupt) as error:
        evidence.failure("gate", error)
    evidence.summary["passed"] = bool(evidence.checks) and all(
        check["status"] == "pass" for check in evidence.checks
    )
    evidence.summary["elapsed_seconds"] = time.monotonic() - evidence.started
    evidence.summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(evidence.output / "summary.json", evidence.summary)
    evidence.event("gate.finished", passed=evidence.summary["passed"])
    return 0 if evidence.summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
