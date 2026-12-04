import subprocess
import sys

import pytest

from copatch_rl.models.project import ContextLimitError, Reply
from copatch_rl.models.ssh_main import SSHMain


def test_persistent_b2_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep real process pipes and the production protocol, replacing only SSH and GPU inference.
    worker = """
import sys
from copatch_rl.models.ssh_main import _serve
from copatch_rl.models.project import ContextLimitError, Reply

class FakeMain:
    def adapter_state(self):
        return {"active_model_id": "bare", "adapter_enabled": False}
    def count_tokens(self, system, user):
        return len(system + user)
    def reply_many(self, prompts, max_tokens):
        if max_tokens > 10:
            raise ContextLimitError("too long")
        return [Reply(user, "bare", self.count_tokens(system, user), 1) for system, user in prompts]

_serve(FakeMain(), "digest", sys.stdout)
"""
    popen = subprocess.Popen

    def local_worker(command, **kwargs):
        assert command[-2] == "gpu"
        assert "cd '/cloud data/repo'" in command[-1]
        return popen([sys.executable, "-c", worker], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", local_worker)
    with SSHMain("gpu", "/cloud data") as main:
        assert main.name == "bare"
        assert main.weights_sha256 == "digest"
        assert main.adapter_state()["adapter_enabled"] is False
        assert main.count_tokens("s", "中\n文") == 4
        with pytest.raises(ContextLimitError, match="too long"):
            main.reply("s", "u", 11)
        assert main.reply("s", "中\n文", 4) == Reply("中\n文", "bare", 4, 1)
        assert len(main.reply_many([("s", "a"), ("s", "b")], 4)) == 2
    assert main.proc.returncode == 0


def test_ssh_startup_failure_is_not_a_context_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    popen = subprocess.Popen
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **kw: popen([sys.executable, "-c", "exit(1)"], **kw)
    )
    main = SSHMain("gpu", "/cloud")
    with pytest.raises(RuntimeError, match="disconnected"), main:
        pytest.fail("The SSH worker exited before sending model identity")
    assert main.proc.returncode == 1
