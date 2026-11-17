import hashlib
from pathlib import Path
from typing import NamedTuple

import pytest

from copatch_rl.training.assets import AssetError, asset_sha256, copatch_main, main, verify_assets


class RegistryFixture(NamedTuple):
    root: Path
    config: Path
    text: str


@pytest.fixture
def registry(tmp_path: Path) -> RegistryFixture:
    root = tmp_path / "assets"
    model = root / "models/main"
    sub = root / "models/sub"
    model.mkdir(parents=True)
    sub.mkdir()
    (model / "config.json").write_text("main config")
    (model / "weights.bin").write_bytes(b"fixture weights")
    (sub / "config.json").write_text("sub config")
    (root / "tasks.json").write_bytes(b"[]")
    config = tmp_path / "assets.toml"
    text = f"""
[assets.main_qwen]
logical_path = "models/main"
model_family = "Qwen"
parameter_target = "4B"
model_id = "Qwen/Qwen3-4B"
revision = "8897db7b41691d938da016859ac1004401784ff1"
checksum = "sha256:{asset_sha256(model).upper()}"

[assets.frozen_sub]
logical_path = "models/sub"
model_id = "example/frozen-coder"
revision = "d9232e4fe7f21353bda109e96d9922dcaab1d6f6"
checksum = "{asset_sha256(sub)}"

[local.role_assets]
main = "main_qwen"
planner = "frozen_sub"
coder = "frozen_sub"
reviewer = "frozen_sub"

[assets.mbpp]
source = "google-research-datasets/mbpp"
logical_path = "tasks.json"
revision = "c997f09006d055135d0abf58ab9638f84974156e"
checksum = "{asset_sha256(root / "tasks.json")}"

[assets.swe_gym]
source = "SWE-Gym/SWE-Gym"
logical_path = "disabled/tasks.json"
enabled = false
"""
    config.write_text(text)
    return RegistryFixture(root, config, text)


def test_verifies_declared_local_assets_without_touching_disabled_candidate(
    registry: RegistryFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COPATCH_ASSETS_ROOT", str(registry.root))
    result = verify_assets(registry.config)

    assert set(result.assets) == {"main_qwen", "frozen_sub", "mbpp"}
    assert result.role_assets["coder"] == result.role_assets["planner"] == "frozen_sub"
    main_asset = result.assets["main_qwen"]
    assert main_asset.path == registry.root / "models/main"
    assert main_asset.revision == "8897db7b41691d938da016859ac1004401784ff1"
    assert main_asset.checksum == asset_sha256(main_asset.path)
    assert main_asset.model_id == "Qwen/Qwen3-4B"
    assert result.assets["mbpp"].checksum == hashlib.sha256(b"[]").hexdigest()

    with pytest.raises(AssetError, match="must exist and be enabled"):
        verify_assets(registry.config, asset_ids=["swe_gym"])


def test_directory_hash_is_independent_of_creation_order_and_includes_paths(
    tmp_path: Path,
) -> None:
    (tmp_path / "z").write_bytes(b"first write")
    (tmp_path / "a").write_bytes(b"second write")
    expected = hashlib.sha256(
        b"a\0"
        + hashlib.sha256(b"second write").digest()
        + b"z\0"
        + hashlib.sha256(b"first write").digest()
    ).hexdigest()

    assert asset_sha256(tmp_path) == expected
    (tmp_path / "a").rename(tmp_path / "b")
    assert asset_sha256(tmp_path) != expected


def test_checksum_failure_and_explicit_selection(registry: RegistryFixture) -> None:
    (registry.root / "tasks.json").write_text("tampered")
    assert set(
        verify_assets(registry.config, root=registry.root, asset_ids=["main_qwen"]).assets
    ) == {"main_qwen"}
    with pytest.raises(AssetError, match="mbpp: SHA-256 mismatch"):
        verify_assets(registry.config, root=registry.root)
    (registry.root / "models/main/weights.bin").write_bytes(b"changed")
    with pytest.raises(AssetError, match="main_qwen: SHA-256 mismatch"):
        verify_assets(registry.config, root=registry.root, asset_ids=["main_qwen"])


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    (
        ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Main requires"),
        ('parameter_target = "4B"', 'parameter_target = "8B"', "Main requires"),
        ("8897db7b41691d938da016859ac1004401784ff1", "main", "full Git commit hash"),
        ('checksum = "sha256:', 'checksum = "not-a-digest-', "SHA-256 digest"),
        ("models/main", "../elsewhere", "relative POSIX path"),
        ("models/main", "/etc", "relative POSIX path"),
    ),
)
def test_rejects_invalid_main_metadata_or_path(
    registry: RegistryFixture, original: str, replacement: str, message: str
) -> None:
    registry.config.write_text(registry.text.replace(original, replacement))
    with pytest.raises(AssetError, match=message):
        verify_assets(registry.config, root=registry.root, asset_ids=["main_qwen"])


def test_rejects_symlink_in_selected_path_or_hash_tree(registry: RegistryFixture) -> None:
    reference = registry.root.parent / "reference"
    reference.write_text("outside fixture")
    (registry.root / "linked.json").symlink_to(reference)
    registry.config.write_text(registry.text.replace("tasks.json", "linked.json"))
    with pytest.raises(AssetError, match="symlinks are not allowed in logical_path"):
        verify_assets(registry.config, root=registry.root, asset_ids=["mbpp"])

    (registry.root / "models/main/extra").symlink_to(reference)
    with pytest.raises(AssetError, match="asset contains a symlink or special file"):
        verify_assets(registry.config, root=registry.root, asset_ids=["main_qwen"])


def test_cli_reports_failure_without_an_asset_root_or_contents(
    registry: RegistryFixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("COPATCH_ASSETS_ROOT", raising=False)
    args = ["--config", str(registry.config), "--asset", "main_qwen"]
    assert main(args) == 1
    assert "set COPATCH_ASSETS_ROOT" in capsys.readouterr().err

    assert main([*args, "--root", str(registry.root)]) == 0
    assert "main_qwen: verified " in capsys.readouterr().out

    (registry.root / "models/main/config.json").unlink()
    assert main([*args, "--root", str(registry.root)]) == 1
    assert "main_qwen: SHA-256 mismatch" in capsys.readouterr().err


def test_copatch_verifies_local_assets(
    registry: RegistryFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "assets",
        "verify",
        "--config",
        str(registry.config),
        "--root",
        str(registry.root),
        "--asset",
        "main_qwen",
    ]
    assert copatch_main(args) == 0
    assert "main_qwen: verified" in capsys.readouterr().out
    (registry.root / "models/main/config.json").write_text("changed")
    assert copatch_main(args) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_copatch_training_help_is_available_without_loading_a_model(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        copatch_main(["train", "--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "--stage" in output and "--config" in output and "--resume" in output
