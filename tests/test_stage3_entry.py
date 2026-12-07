import runpy
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from copatch_rl import cli


def test_installed_batch_keeps_full_dev_and_uses_remote_only_for_b2(monkeypatch, tmp_path):
    entry = runpy.run_path(str(Path("scripts/run_stage3.py")))["main"]
    ns = entry.__globals__
    tasks = [
        SimpleNamespace(instance_id=str(i), base_commit="base", image_tag=f"image{i}", split="dev")
        for i in range(20)
    ]
    calls = []
    probes = []
    modes = []
    remote = SimpleNamespace(weights_sha256="digest")

    def run(all_tasks, **kw):
        assert all_tasks == tasks
        modes.append((kw["config"].mode, kw["output_dir"], kw["sub_model"].name))
        calls.append((kw["only_instance_id"], kw["main_model"], kw["main_weights_sha256"]))
        return {"completed": 1, "total": 20, "summary": {"ungraded_tasks": []}}

    monkeypatch.chdir(tmp_path)
    Path("manifests").mkdir()
    Path("manifests/stage0_manifest.json").write_text("{}")
    ns.update(
        FrozenManifest=SimpleNamespace(
            model_validate_json=lambda _: SimpleNamespace(entries=tasks)
        ),
        load_tasks_jsonl=lambda _: tasks,
        load_grader_extras=lambda _: {
            t.instance_id: SimpleNamespace(test_patch="x") for t in tasks
        },
        load_training_settings=lambda _: SimpleNamespace(harness=None),
        SSHMain=lambda *_: nullcontext(remote),
        make_container_grader=lambda *a, **kw: None,
        make_docker_workspace_factory=lambda **kw: None,
        run_batch_evaluation=run,
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "image1\nother\n")
    monkeypatch.setattr(sys, "argv", ["stage3"])
    with pytest.raises(SystemExit, match="Missing images"):
        entry()
    sys.argv.append("--available")
    entry()
    assert not calls
    sys.argv.extend(["--remote-root", "/cloud", "--run", "b0", "b1", "b2"])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.setenv("DEEPSEEK_MODEL", "fixture-worker")
    monkeypatch.setattr(cli.VLLMClient, "count_tokens", lambda self, *_: probes.append(self.name))
    entry()
    assert not probes
    assert modes[0] == ("hybrid", Path("artifacts/stage3-deepseek/b0"), "fixture-worker")
    expected = [("1", None, None), ("1", None, None), ("1", remote, "digest")]
    assert calls == expected
    calls.clear()
    modes.clear()
    model = "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ"
    sys.argv.extend(["--sub-model", model])
    with pytest.raises(ValueError, match="--sub vllm"):
        entry()
    sys.argv.extend(["--sub", "vllm"])
    entry()
    assert modes[0] == ("local", Path("artifacts/stage3/b0"), model)
    assert probes == [model]
    assert calls == expected
