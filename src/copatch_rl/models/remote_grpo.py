"""Dell-side client for one resident GRPO policy over SSH or a local process pipe."""

from __future__ import annotations

import json
import random
import shlex
import subprocess
from pathlib import Path
from typing import Any, Literal

from copatch_rl.contracts import Difficulty, MainGeneration
from copatch_rl.models.project import ContextLimitError, Reply, SampledReply
from copatch_rl.training.config import GRPOSettings
from copatch_rl.training.grpo_wire import (
    GRPOStepResult,
    pack_group,
    validate_group_policy,
    wire_digest,
)
from copatch_rl.training.rollout import RolloutGroup


def ssh_grpo_command(
    host: str,
    *,
    repo: str | Path,
    base_model: str | Path,
    b3_lora: str | Path,
    config: str | Path,
    run_dir: str | Path,
    run_id: str,
    device: str = "cuda",
    forced_command: str | None = None,
) -> list[str]:
    """Use the configured SSH host. A restricted key can select a fixed server-side command."""
    args = [
        ".venv/bin/python",
        "-m",
        "copatch_rl.training.grpo_server",
        "--base-model",
        str(base_model),
        "--b3-lora",
        str(b3_lora),
        "--config",
        str(config),
        "--run-dir",
        str(run_dir),
        "--run-id",
        run_id,
        "--device",
        device,
    ]
    command = (
        shlex.quote(forced_command)
        if forced_command is not None
        else f"cd {shlex.quote(str(repo))} && exec {shlex.join(args)}"
    )
    return [
        "ssh",
        "-T",
        "-S",
        "none",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "--",
        host,
        command,
    ]


def _next_seed(generator: object | None) -> int:
    if generator is None:
        return random.getrandbits(63)
    if isinstance(generator, random.Random):
        return generator.getrandbits(63)
    # The Dell runner uses random.Random and does not need PyTorch installed.
    import torch

    if not isinstance(generator, torch.Generator):
        raise TypeError("GRPO generator must be a random.Random or torch.Generator")
    return int(
        torch.empty((), dtype=torch.int64, device=generator.device).random_(generator=generator)
    )


class RemoteGRPOMain:
    def __init__(self, command: list[str]) -> None:
        self.command = command
        self.state: dict[str, Any] = {}

    def __enter__(self) -> RemoteGRPOMain:
        self.proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"
        )
        try:
            self.state = self._read()
            for field in (
                "cursor",
                "updates_completed",
                "policy_version",
                "weights_digest",
                "reference_digest",
                "run_id",
                "last_result",
            ):
                if field not in self.state:
                    raise RuntimeError(f"Missing {field} in GRPO server handshake")
        except BaseException:
            self.proc.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.__exit__(*exc)

    def _read(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line.endswith("\n"):
            raise ConnectionError(
                "GRPO worker disconnected. Reconnect and check its checkpoint cursor."
            )
        result = json.loads(line)
        if "context_limit" in result:
            raise ContextLimitError(result["context_limit"])
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def _request(self, op: str, **params: object) -> dict[str, Any]:
        assert self.proc.stdin is not None
        print(
            json.dumps({"op": op, **params}, ensure_ascii=False, allow_nan=False),
            file=self.proc.stdin,
            flush=True,
        )
        return self._read()

    @property
    def name(self) -> str:
        return self.state["policy_version"]

    def adapter_state(self) -> dict[str, object]:
        origin = self.state.get("b3_lora_path")
        return {
            "base_path": self.state.get("base_model_path"),
            "adapter_path": origin if not self.state["updates_completed"] else None,
            "source_adapter_path": origin,
            "adapter_enabled": True,
            "active_model_id": self.name,
            "weights_digest": self.state["weights_digest"],
        }

    def zero_step_verify(self) -> dict[str, Any]:
        gate = self._request("zero_step_verify")
        if (
            gate["max_abs_logprob_diff"] != 0.0
            or gate["mean_kl"] != 0.0
            or gate["reference_digest"] != self.state["reference_digest"]
            or gate["current_cursor"] != self.state["cursor"]
        ):
            raise RuntimeError("Remote B3 policy and reference failed zero-step verification")
        self.state["zero_step"] = {k: v for k, v in gate.items() if k != "current_cursor"}
        return gate

    def count_tokens(self, system: str, user: str) -> int:
        return self._request("count_tokens", system=system, user=user)["count"]

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        return self.reply_many([(system, user)], max_tokens)[0]

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        if not prompts:
            return []
        out = self._request("reply", prompts=prompts, max_tokens=max_tokens)
        replies = [Reply(**row) for row in out["replies"]]
        if len(replies) != len(prompts) or any(r.model != self.name for r in replies):
            raise RuntimeError("Remote evaluation replies do not match the current policy or batch")
        return replies

    def sample_for_grpo(
        self,
        system: str,
        user: str,
        *,
        turn: Literal[1, 2, 3],
        max_tokens: int,
        temperature: float = 1.0,
        generator: object | None = None,
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> SampledReply:
        if (temperature, top_p, top_k) != (1.0, 1.0, 0):
            raise ValueError("GRPO sampling requires temperature=1, top_p=1 and top_k=0")
        if seed is not None and generator is not None:
            raise ValueError("Supply a seed or a generator, not both")
        identity = {k: self.state[k] for k in ("policy_version", "weights_digest")}
        out = self._request(
            "sample_for_grpo",
            system=system,
            user=user,
            turn=turn,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=_next_seed(generator) if seed is None else seed,
            **identity,
        )
        reply = Reply(**out["reply"])
        gen = MainGeneration.model_validate(out["generation"])
        expected_params = {
            **identity,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "old_logprob_source": "sampling_step",
        }
        if (
            any(gen.generation_params.get(k) != v for k, v in expected_params.items())
            or reply.model != self.name
            or gen.turn != turn
            or len(gen.input_ids) != reply.input_tokens
            or len(gen.generated_ids) != reply.output_tokens
        ):
            raise RuntimeError("GRPO sample identity or token counts do not match the request")
        return SampledReply(reply, gen)

    def grpo_step(
        self, group: RolloutGroup, difficulty: Difficulty, grpo_config: GRPOSettings
    ) -> dict[str, Any]:
        cursor = self.state["cursor"]
        if group.group_id != f"g{cursor:04d}":
            raise ValueError("GRPO group_id does not match the current checkpoint cursor")
        identity = {k: self.state[k] for k in ("policy_version", "weights_digest")}
        validate_group_policy(group, **identity)
        projected = pack_group(group)
        result = self._request(
            "grpo_step",
            group=projected,
            difficulty=difficulty,
            cursor=cursor,
            grpo_config=grpo_config.model_dump(mode="json"),
            **identity,
        )
        result = GRPOStepResult.model_validate(result).model_dump(mode="json")
        if (
            result["group_sha256"] != wire_digest(projected)
            or result["instance_id"] != group.trajectories[0].episode.instance_id
            or result["policy_version_before"] != self.name
            or result["weights_digest_before"] != identity["weights_digest"]
            or result["cursor"] != cursor + 1
            or result["updates_completed"] != self.state["updates_completed"] + result["updated"]
            or result["reference_digest"] != self.state["reference_digest"]
        ):
            raise RuntimeError("GRPO receipt does not match the submitted group or checkpoint")
        self.state.update(
            {
                k: result[k]
                for k in ("cursor", "updates_completed", "policy_version", "weights_digest")
            },
            last_result=result.copy(),
        )
        return result

    def export_snapshot(self, name: str) -> dict[str, Any]:
        result = self._request("export_snapshot", name=name)
        if result["weights_digest"] != self.state["weights_digest"]:
            raise RuntimeError("Snapshot does not match the current policy")
        return result

    def finish_and_shutdown(self) -> dict:
        return self._request(
            "finish_and_shutdown",
            policy_version=self.state["policy_version"],
            weights_digest=self.state["weights_digest"],
        )
