import json
from pathlib import Path

import pytest

from copatch_rl.app.cli import configured_service
from copatch_rl.app.config import load_run
from copatch_rl.app.demo import INITIAL, build_demo
from copatch_rl.contracts import Role
from copatch_rl.models import LocalModelClient, OpenAICompatibleClient


def _inputs(tmp_path: Path, mode: str = "local") -> tuple[Path, Path]:
    _, task, _ = build_demo(tmp_path / "artifacts", "template")
    task_path = tmp_path / "task.json"
    task_path.write_text(task.model_dump_json(), encoding="utf-8")
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "solution.py").write_text(INITIAL)
    (initial / "README.txt").write_text("public read-only context")
    suite = {
        "suite_id": task.public_suite_id,
        "task_id": task.task_id,
        "source_path": "solution.py",
        "function": "count_positive",
        "cases": [{"case_id": "edge", "args_json": "[[-1,0,1]]", "expected_json": "1"}],
    }
    (tmp_path / "public.json").write_text(json.dumps(suite))
    sub = (
        'backend = "local"\nmodel_id = "sub-fixture"\nrevision = "locked-v1"\n'
        'model_path = "models/sub"\n'
        if mode == "local"
        else 'backend = "http"\nendpoint = "https://example.test/v1/chat/completions"\n'
        'model = "frozen-online"\napi_key_env = "UNUSED_FIXTURE_KEY"\n'
    )
    config = (
        f'[run]\nmode = "{mode}"\npolicy_version = "policy-v1"\nseed = 42\n'
        'artifacts = "artifacts"\nworkflow = "dynamic"\n'
        '[main]\nmodel_id = "main-fixture"\nrevision = "locked-v1"\n'
        'model_path = "models/main"\nadapter_path = "models/main-adapter"\n'
        f"[sub]\n{sub}"
        '[execution]\nroot = "workspaces"\ninitial_root = "initial"\n'
        'readable_files = ["solution.py", "README.txt"]\npublic_suite = "public.json"\n'
        f'image = "sha256:{"a" * 64}"\n'
        "[execution.limits]\nseconds = 2\nmemory_mb = 128\n"
        "[prices]\nmain = [0.0, 0.0]\n"
    )
    config_path = tmp_path / "runtime.toml"
    config_path.write_text(config)
    return task_path, config_path


@pytest.mark.parametrize("mode", ["local", "hybrid"])
def test_standard_config_constructs_real_adapters_without_loading_models(
    tmp_path: Path, mode
) -> None:
    pytest.importorskip("copatch_rl.execution.fixtures", reason="requires the C integration tree")
    task_path, config_path = _inputs(tmp_path, mode)
    runtime, task, config = load_run(task_path, config_path, "configured")
    assert config.mode == mode
    assert runtime.artifacts == tmp_path / "artifacts"
    assert isinstance(runtime.main_client, LocalModelClient)
    assert runtime.main_client.model is None
    assert runtime.main_client.settings.role_group == "main"
    assert runtime.main_client.settings.model_path == tmp_path / "models/main"
    assert runtime.backend.task_id == task.task_id
    assert runtime.backend.read_file("README.txt") == "public read-only context"
    assert set(runtime.readable_files) == {"solution.py", "README.txt"}
    assert runtime.sub_clients[Role.CODER] is runtime.sub_clients[Role.REVIEWER]
    sub = runtime.sub_clients[Role.CODER]
    if mode == "local":
        assert isinstance(sub, LocalModelClient)
        assert sub.model is None
        assert sub.settings.role_group == "sub"
    else:
        assert isinstance(sub, OpenAICompatibleClient)
        assert sub.settings.api_key_env == "UNUSED_FIXTURE_KEY"


def test_configured_resume_uses_fresh_physical_workspace_with_same_identity(tmp_path: Path) -> None:
    pytest.importorskip("copatch_rl.execution.fixtures", reason="requires the C integration tree")
    task_path, config_path = _inputs(tmp_path)
    first, _, _ = load_run(task_path, config_path, "same")
    second, _, _ = load_run(task_path, config_path, "same", resume=True)
    assert first.backend.workspace_id == second.backend.workspace_id == "same"
    second.backend.restore_state(first.backend.export_state())
    assert second.backend.code_hash() == first.backend.code_hash()


def test_artifacts_override_consumes_configured_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("copatch_rl.execution.fixtures", reason="requires the C integration tree")
    task_path, config_path = _inputs(tmp_path)
    runtime, _, _ = load_run(task_path, config_path, "override", tmp_path / "override")
    assert runtime.artifacts == tmp_path / "override"


def test_authorized_new_files_are_created_with_exact_patch(tmp_path: Path) -> None:
    pytest.importorskip("copatch_rl.execution.fixtures", reason="requires the C integration tree")
    task_path, config_path = _inputs(tmp_path)
    task = json.loads(task_path.read_text())
    task["allowed_files"].append("helper.py")
    task_path.write_text(json.dumps(task))
    text = config_path.read_text().replace(
        "[execution]\n", '[execution]\nnew_files = ["helper.py"]\n'
    )
    config_path.write_text(text)
    runtime, _, _ = load_run(task_path, config_path, "addition")
    assert "helper.py" in runtime.readable_files
    previous = runtime.backend.code_hash()
    patch = "--- /dev/null\n+++ b/helper.py\n@@ -0,0 +1 @@\n+VALUE = 1\n"
    assert runtime.backend.apply_patch("helper.py", patch, previous) != previous
    assert runtime.backend.read_file("helper.py") == "VALUE = 1\n"
    resumed, _, _ = load_run(task_path, config_path, "addition", resume=True)
    resumed.backend.restore_state(runtime.backend.export_state())
    assert resumed.backend.read_file("helper.py") == "VALUE = 1\n"


def test_new_file_requires_task_authorization(tmp_path: Path) -> None:
    pytest.importorskip("copatch_rl.execution.fixtures", reason="requires the C integration tree")
    task_path, config_path = _inputs(tmp_path)
    config_path.write_text(
        config_path.read_text().replace("[execution]\n", '[execution]\nnew_files = ["bad.py"]\n')
    )
    with pytest.raises(ValueError, match="authorized"):
        load_run(task_path, config_path, "unauthorized")
    assert not (tmp_path / "workspaces" / "unauthorized").exists()


def test_registered_configuration_change_fails_before_factory_or_provider(tmp_path: Path) -> None:
    task_path, config_path = _inputs(tmp_path)
    service = configured_service(task_path, config_path)
    try:
        config_path.write_text(config_path.read_text() + "\n# changed after registration\n")
        row = service.submit("changed", {}, background=False)
        assert row["status"] == "failed"
        assert row["error"] == "ValueError"
        assert service.inspect("changed")["events"] == []
    finally:
        service.close()


@pytest.mark.parametrize("mutation", ["role", "mode", "main_backend", "section"])
def test_invalid_model_configuration_is_rejected_before_loading(tmp_path: Path, mutation) -> None:
    task_path, config_path = _inputs(tmp_path)
    text = config_path.read_text()
    if mutation == "role":
        text = text.replace("[main]\n", '[main]\nrole_group = "sub"\n')
    elif mutation == "mode":
        text = text.replace('mode = "local"', 'mode = "hybrid"')
    elif mutation == "main_backend":
        text = text.replace("[main]\n", '[main]\nbackend = "http"\n')
    else:
        text += '\n[secrets]\nkey = "must-not-load"\n'
    config_path.write_text(text)
    with pytest.raises(ValueError):
        load_run(task_path, config_path, "invalid")
