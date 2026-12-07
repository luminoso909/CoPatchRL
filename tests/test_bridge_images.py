from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from copatch_rl.training import bridge_images as im

GIB = 1 << 30


@pytest.fixture
def docker(monkeypatch):
    state = {
        "images": {"train:next", "train:late", "train:done", "other:latest"},
        "docker": GIB,
        "windows": 30 * GIB,
        "calls": [],
    }

    def cli(*args, check=True):
        state["calls"].append(args)
        if args[0] == "info":
            return SimpleNamespace(stdout="/var/lib/docker\n")
        if args[1] == "ls":
            return SimpleNamespace(stdout="\n".join(state["images"]))
        if args[1] == "rm":
            state["images"].remove(args[-1])
            state["docker"] += 2 * GIB
            return SimpleNamespace(returncode=0)
        assert args[1] == "inspect"
        ok = args[-1] in state["images"]
        assert ok or not check
        return SimpleNamespace(returncode=0 if ok else 1, stdout="sha256:toy" if ok else "")

    def usage(path):
        return SimpleNamespace(free=state["windows" if str(path) == "/mnt/d" else "docker"])

    monkeypatch.setattr(im, "_docker", cli)
    monkeypatch.setattr(im.shutil, "disk_usage", usage)
    monkeypatch.setattr(im.os.path, "ismount", lambda _: True)
    monkeypatch.setattr(im.time, "sleep", lambda _: None)
    return state


def test_rotation_preserves_current_unrelated_and_next_needed(docker, monkeypatch):
    tags = ["train:done", "train:new", "train:next", "train:late", "train:new"]

    def pull(tag):
        assert tag not in docker["images"]
        docker["images"].add(tag)
        return 0, "ok"

    monkeypatch.setattr(im, "_pull", pull)
    receipt = im.ensure_train_image(tags, 1)
    assert receipt["evicted"] == ["train:done", "train:late"]
    assert receipt["pulled"] and receipt["image_id"] == "sha256:toy"
    assert docker["images"] == {"train:new", "other:latest", "train:next"}
    assert not im.ensure_train_image(tags, 4)["pulled"]
    assert sum(call[:2] == ("image", "inspect") for call in docker["calls"]) == 3


def test_failed_pull_retries_then_verifies(docker, monkeypatch):
    docker["docker"] = 8 * GIB
    tags = ["train:new", "train:next"]

    def pull(tag):
        if docker["images"].issuperset(tags):
            return 0, ""
        docker["images"].add(tag)
        return 1, "temporary network failure"

    spy = Mock(side_effect=pull)
    monkeypatch.setattr(im, "_pull", spy)
    assert im.ensure_train_image(tags, 0)["pulled"]
    assert spy.call_count == 2


def test_disk_guard_protects_unrelated_images_and_windows(docker):
    with pytest.raises(OSError, match="Docker has"):
        im.ensure_train_image(["train:next"], 0)
    assert len(docker["images"]) == 4
    docker["windows"] = 20 * GIB
    with pytest.raises(OSError, match="Windows D"):
        im.ensure_train_image(["train:next"], 0)


def test_pull_aborts_on_d_guard(monkeypatch):
    proc = Mock()
    proc.poll.return_value = None
    cm = MagicMock()
    cm.__enter__.return_value = proc
    monkeypatch.setattr(im.subprocess, "Popen", lambda *a, **kw: cm)
    monkeypatch.setattr(im, "check_d_space", Mock(side_effect=OSError("Windows D")))
    with pytest.raises(OSError):
        im._pull("train:new")
    proc.kill.assert_called_once()
