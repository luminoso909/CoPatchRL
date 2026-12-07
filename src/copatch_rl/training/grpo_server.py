"""Resident dual-LoRA GRPO worker. One SSH stdio connection owns one training run."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import torch

from copatch_rl.contracts import Difficulty
from copatch_rl.models.project import ContextLimitError, LocalQwen
from copatch_rl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
from copatch_rl.training.config import TrainingSettings, load_training_settings
from copatch_rl.training.grpo_adapter import (
    grpo_step,
    main_logprobs,
    ref_main_logprobs,
    sample_main_turn,
    schulman_kl,
)
from copatch_rl.training.grpo_wire import (
    GRPOStepResult,
    unpack_group,
    validate_group_policy,
    wire_digest,
)
from copatch_rl.training.model_setup import (
    parameters_digest,
    prepare_grpo_from_b3_lora,
    reference_weights_digest,
)
from copatch_rl.training.rollout import GroupVarianceKind, RolloutGroup, classify_group_variance


class ResidentGRPO:
    def __init__(
        self,
        settings: TrainingSettings,
        base_model: Path,
        b3_lora: Path,
        run_dir: Path,
        run_id: str,
        device: str,
        *,
        formal_120: bool = False,
    ) -> None:
        if settings.grpo.temperature != 1.0:
            raise ValueError("The distributed GRPO sampler requires temperature=1")
        self.settings = settings
        self.formal_120 = formal_120
        self.run_dir = run_dir
        self.checkpoint = run_dir / "checkpoints" / "latest.pt"
        self.device = torch.device(device)
        self.model, self.tokenizer, self.optimizer = prepare_grpo_from_b3_lora(
            settings, base_model, b3_lora, device=device
        )
        self.model.eval()
        with (b3_lora / "adapter_model.safetensors").open("rb") as f:
            b3_sha = hashlib.file_digest(f, "sha256").hexdigest()
        self.identity = {
            "run_id": run_id,
            "base_model_path": str(base_model.resolve()),
            "b3_lora_path": str(b3_lora.resolve()),
            "b3_lora_sha256": b3_sha,
            "b3_config_sha256": hashlib.sha256(
                (b3_lora / "adapter_config.json").read_bytes()
            ).hexdigest(),
            "config_sha256": wire_digest(settings.model_dump(mode="json")),
        }
        if formal_120:
            self.identity["schedule"] = "formal-120"
        self.reference_digest = reference_weights_digest(self.model)
        self.cursor = self.updates = 0
        self.zero_step = self.last_result = None
        self.weights_digest = self._weights_digest()
        if self.checkpoint.exists():
            self._restore()
            self._export_due_snapshot()

    def _weights_digest(self) -> str:
        policy = parameters_digest(
            [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        )
        return hashlib.sha256((self.reference_digest + policy).encode()).hexdigest()

    def _save(self) -> None:
        save_checkpoint(
            self.checkpoint,
            self.model,
            self.optimizer,
            identity=self.identity,
            state=CheckpointState(
                global_step=self.updates,
                sampler_state={
                    "cursor": self.cursor,
                    "zero_step": self.zero_step,
                    "last_result": self.last_result,
                    "weights_digest": self.weights_digest,
                },
            ),
        )

    def _restore(self) -> None:
        saved = load_checkpoint(self.checkpoint, self.model, self.optimizer, identity=self.identity)
        state = saved.sampler_state
        self.cursor, self.updates = state["cursor"], saved.global_step
        self.zero_step, self.last_result = state["zero_step"], state["last_result"]
        self.weights_digest = self._weights_digest()
        if self.weights_digest != state["weights_digest"]:
            raise RuntimeError("Restored policy digest differs from the committed checkpoint")

    @property
    def policy_version(self) -> str:
        return f"b4-u{self.updates:04d}-g{self.cursor:04d}"

    def state(self) -> dict:
        base_weight = self.model.get_input_embeddings().weight
        return {
            **self.identity,
            "formal_120": self.formal_120,
            "cursor": self.cursor,
            "updates_completed": self.updates,
            "weights_digest": self.weights_digest,
            "reference_digest": self.reference_digest,
            "policy_version": self.policy_version,
            "zero_step": self.zero_step,
            "last_result": self.last_result,
            "device": base_weight.device.type,
            "dtype": str(base_weight.dtype).removeprefix("torch."),
        }

    def _memory(self) -> dict:
        cuda = self.device.type == "cuda"
        return {
            "device": str(self.device),
            "allocated_bytes": torch.cuda.memory_allocated(self.device) if cuda else 0,
            "reserved_bytes": torch.cuda.memory_reserved(self.device) if cuda else 0,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if cuda else 0,
        }

    def _main(self) -> LocalQwen:
        return LocalQwen.from_loaded(
            self.model,
            self.tokenizer,
            name=self.policy_version,
            base_name=self.identity["base_model_path"],
        )

    @torch.no_grad()
    def zero_step_verify(self) -> dict:
        if self.zero_step is None:
            if self.cursor != 0:
                raise ValueError("A zero-step gate cannot be created after training")
            prefix = tuple(self.tokenizer.encode("Alignment check", add_special_tokens=False))
            turn = sample_main_turn(
                self.model,
                prefix,
                turn=1,
                max_tokens=4,
                temperature=1.0,
                generator=torch.Generator().manual_seed(42),
                stop_ids=set(),
            )
            current = main_logprobs(self.model, turn)
            reference = ref_main_logprobs(self.model, turn)
            diff = float((current - reference).abs().max())
            mean_kl = float(schulman_kl(current, reference).mean())
            if diff != 0 or mean_kl != 0 or self.model.active_adapter != "default":
                raise RuntimeError(
                    f"Zero-step gate failed: logprob difference={diff}, KL={mean_kl}"
                )
            self.zero_step = {
                "verified_at_cursor": 0,
                "max_abs_logprob_diff": diff,
                "mean_kl": mean_kl,
                "reference_weights_digest": self.reference_digest,
                "reference_digest": self.reference_digest,
                "weights_digest": self.weights_digest,
                "tokens_checked": len(turn.generated_ids),
                "memory": self._memory(),
            }
            try:
                self._save()
            except Exception:
                self.zero_step = None
                raise
        return {**self.zero_step, "current_cursor": self.cursor}

    def _check_policy(self, request: dict) -> None:
        if self.zero_step is None:
            raise ValueError("Pass zero_step_verify before sampling or training")
        if (request["policy_version"], request["weights_digest"]) != (
            self.policy_version,
            self.weights_digest,
        ):
            raise ValueError("Stale policy_version or weights_digest")
        if self.model.active_adapter != "default":
            raise RuntimeError("Trainable policy adapter is not active")

    def _sample(self, req: dict) -> dict:
        self._check_policy(req)
        if (req["temperature"], req["top_p"], req["top_k"]) != (1.0, 1.0, 0):
            raise ValueError("GRPO sampling requires temperature=1, top_p=1, top_k=0")
        sampled = self._main().sample_for_grpo(
            req["system"],
            req["user"],
            turn=req["turn"],
            max_tokens=req["max_tokens"],
            temperature=1.0,
            generator=torch.Generator().manual_seed(req["seed"]),
        )
        record = sampled.generation.model_dump(mode="json")
        record["generation_params"].update(
            policy_version=self.policy_version, weights_digest=self.weights_digest, seed=req["seed"]
        )
        return {"reply": asdict(sampled.reply), "generation": record}

    @torch.no_grad()
    def _verify_skipped_group(self, group: RolloutGroup) -> None:
        # The existing optimizer verifies behavior logprobs during backprop. A tied group
        # never enters backprop, but it still counts towards the engineering probe.
        if classify_group_variance(group) == GroupVarianceKind.HOMOGENEOUS:
            for trace in group.trajectories:
                for turn in trace.main_generations:
                    if any(turn.loss_mask):
                        replay = main_logprobs(self.model, turn)
                        old = replay.new_tensor(
                            [
                                v
                                for v, keep in zip(turn.old_logprobs, turn.loss_mask, strict=True)
                                if keep
                            ]
                        )
                        if not torch.allclose(
                            replay, old, rtol=0, atol=self.settings.grpo.on_policy_tolerance
                        ):
                            raise ValueError("Old logprobs differ on a homogeneous group")

    def _step(self, req: dict) -> dict:
        self._check_policy(req)
        cfg = self.settings.grpo
        if req["grpo_config"] != cfg.model_dump(mode="json"):
            raise ValueError("Dell and trainer GRPO configurations differ")
        if req["cursor"] != self.cursor:
            raise ValueError("Stale group cursor")
        if self.formal_120 and self.cursor >= 120:
            raise ValueError("Formal 120-group schedule is complete")
        group = unpack_group(req["group"])
        if group.group_id != f"g{self.cursor:04d}" or not group.complete or group.group_size != 4:
            raise ValueError("Expected the complete next G=4 group")
        validate_group_policy(group, self.policy_version, self.weights_digest)
        difficulty = Difficulty(req["difficulty"])
        started = time.monotonic()
        self._verify_skipped_group(group)
        digest_before = self.weights_digest
        version_before = self.policy_version
        index = self.cursor
        try:
            step = grpo_step(
                self.model,
                self.optimizer,
                group,
                difficulty=difficulty,
                completion_budget=cfg.completion_budget,
                clip_epsilon=cfg.clip_epsilon,
                kl_beta=cfg.kl_beta,
                on_policy_tolerance=cfg.on_policy_tolerance,
            )
            if step.reference_digest != self.reference_digest:
                raise RuntimeError("Frozen reference changed since the zero-step gate")
            self.cursor += 1
            self.updates += int(step.updated)
            self.weights_digest = self._weights_digest()
            self.last_result = GRPOStepResult.model_validate(
                {
                    "group_index": index,
                    "group_id": group.group_id,
                    "group_sha256": wire_digest(req["group"]),
                    "instance_id": group.trajectories[0].episode.instance_id,
                    "cursor": self.cursor,
                    "updates_completed": self.updates,
                    "updated": step.updated,
                    "variance_kind": step.variance_kind.value,
                    "loss": step.loss,
                    "mean_kl": step.mean_kl,
                    "grad_norm": step.grad_norm,
                    "active_tokens": step.active_tokens,
                    "per_episode_active_tokens": list(step.per_episode_active_tokens),
                    "reference_digest": self.reference_digest,
                    "policy_version": self.policy_version,
                    "weights_digest": self.weights_digest,
                    "policy_version_before": version_before,
                    "weights_digest_before": digest_before,
                    "step_elapsed_s": time.monotonic() - started,
                    "memory": self._memory(),
                }
            ).model_dump(mode="json")
            self._save()
        except Exception:
            # The optimizer may already have stepped. Only a durable checkpoint can be served.
            self._restore()
            raise
        self._export_due_snapshot()
        return self.last_result

    def _export_due_snapshot(self) -> None:
        if (
            self.formal_120
            and self.last_result
            and self.last_result["updated"]
            and self.updates % self.settings.grpo.dev_eval_every_updates == 0
        ):
            self._export(f"update-{self.updates:04d}")

    def _export(self, name: str) -> dict:
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Snapshot name must be a single directory name")
        parent = self.run_dir / "snapshots"
        target = parent / name
        result = {
            "path": str(target),
            "policy_version": self.policy_version,
            "weights_digest": self.weights_digest,
        }
        if target.exists():
            if json.loads((target / "snapshot.json").read_text()) != result:
                raise ValueError("Existing snapshot belongs to a different policy")
        else:
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=parent) as tmp:
                stage = Path(tmp) / name
                self.model.save_pretrained(stage, selected_adapters=["default"])
                (stage / "snapshot.json").write_text(json.dumps(result))
                stage.rename(target)
        return result

    def _finish_and_shutdown(self, req: dict) -> dict:
        self._check_policy(req)
        if not self.formal_120 or self.device.type != "cuda" or self.cursor != 120:
            raise ValueError("Shutdown requires a completed formal CUDA run")
        final = self.run_dir / "snapshots" / "final"
        for file in (
            self.checkpoint,
            final / "adapter_model.safetensors",
            final / "adapter_config.json",
        ):
            if not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Missing final artifact: {file.name}")
        receipt = self._export("final")  # verifies existing snapshot identity
        return {**receipt, "shutdown_requested": True, "cursor": self.cursor}

    def dispatch(self, req: dict) -> dict:
        match req["op"]:
            case "zero_step_verify":
                return self.zero_step_verify()
            case "count_tokens":
                return {"count": self._main().count_tokens(req["system"], req["user"])}
            case "reply":
                replies = self._main().reply_many(req["prompts"], req["max_tokens"])
                return {"replies": [asdict(reply) for reply in replies]}
            case "sample_for_grpo":
                return self._sample(req)
            case "grpo_step":
                return self._step(req)
            case "finish_and_shutdown":
                return self._finish_and_shutdown(req)
            case "export_snapshot":
                return self._export(req["name"])
            case _:
                raise ValueError("Unknown GRPO bridge operation")


def serve(worker: ResidentGRPO, requests: TextIO, output: TextIO) -> None:
    print(json.dumps(worker.state(), allow_nan=False), file=output, flush=True)
    for line in requests:
        try:
            result = worker.dispatch(json.loads(line))
        except ContextLimitError as exc:
            result = {"context_limit": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            result = {"error": str(exc)}
        except (RuntimeError, OSError) as exc:
            # Return the reason before closing the stream. Reconnect from the durable checkpoint.
            print(json.dumps({"error": str(exc)}), file=output, flush=True)
            raise
        try:
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
        finally:
            if result.get("shutdown_requested"):
                # A lost acknowledgement must not leave the completed paid instance running.
                subprocess.Popen(
                    ["/usr/bin/shutdown"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
        if result.get("shutdown_requested"):
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--b3-lora", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--formal-120", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if any(run_dir.is_relative_to(p.resolve()) for p in (args.base_model, args.b3_lora)):
        parser.error("Use an independent run directory outside the sealed model directories")
    run_dir.mkdir(parents=True, exist_ok=True)
    output = sys.stdout
    with (run_dir / ".worker.lock").open("a") as lock, redirect_stdout(sys.stderr):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = ResidentGRPO(
            load_training_settings(args.config),
            args.base_model,
            args.b3_lora,
            run_dir,
            args.run_id,
            args.device,
            formal_120=args.formal_120,
        )
        serve(worker, sys.stdin, output)


if __name__ == "__main__":
    main()
