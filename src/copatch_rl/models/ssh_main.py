"""Run the frozen Stage 3 B2 Main on the GPU host over one SSH connection."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from copatch_rl.models.project import ContextLimitError, LocalQwen, Reply


class SSHMain:
    def __init__(self, host: str, remote_root: str) -> None:
        repo = shlex.quote(f"{remote_root}/repo")
        command = f"cd {repo} && exec .venv/bin/python -m copatch_rl.models.ssh_main"
        self.command = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            host,
            command,
        ]

    def __enter__(self) -> SSHMain:
        self.proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"
        )
        try:
            hello = self._read()
            self._state = hello["state"]
            self.name = self._state["active_model_id"]
            self.weights_sha256 = hello["weights_sha256"]
        except BaseException:
            self.proc.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.__exit__(*exc)

    def adapter_state(self) -> dict[str, object]:
        return self._state.copy()

    def _read(self):
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("B2 SSH worker disconnected. Check its stderr.")
        result = json.loads(line)
        if "context_limit" in result:
            raise ContextLimitError(result["context_limit"])
        return result

    def _request(self, **request: object):
        assert self.proc.stdin is not None
        print(json.dumps(request), file=self.proc.stdin, flush=True)
        return self._read()

    def count_tokens(self, system: str, user: str) -> int:
        return self._request(system=system, user=user)["count"]

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        return self.reply_many([(system, user)], max_tokens)[0]

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        result = self._request(prompts=prompts, max_tokens=max_tokens)
        return [Reply(**item) for item in result["replies"]]


def _serve(model: LocalQwen, weights_sha256: str, output: TextIO) -> None:
    hello = {"state": model.adapter_state(), "weights_sha256": weights_sha256}
    print(json.dumps(hello), file=output, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            if "prompts" in request:
                result = {"replies": [asdict(r) for r in model.reply_many(**request)]}
            else:
                result = {"count": model.count_tokens(**request)}
        except ContextLimitError as exc:
            result = {"context_limit": str(exc)}
        print(json.dumps(result), file=output, flush=True)


if __name__ == "__main__":
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        from copatch_rl.training.model_setup import parameters_digest

        main = LocalQwen(Path("../models/Qwen3-1.7B"), device="cuda", dtype="bfloat16")
        _serve(main, parameters_digest(list(main.model.named_parameters())), wire)
