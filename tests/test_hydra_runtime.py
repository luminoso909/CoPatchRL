"""Check Git cleanup on inert fixture files, without running repository code."""

import subprocess
from pathlib import Path

import pytest

from copatch_rl.execution.grader import _build_swe_gym_runner_script
from copatch_rl.execution.project import (
    HYDRA_GENERATED,
    RepoWorkspace,
    export_and_verify_patch,
    verify_clean_git_history,
)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.mark.parametrize("same_revision", [True, False])
def test_hydra_cleanup_preserves_only_matching_generated_modules(
    tmp_path: Path, same_revision: bool
) -> None:
    repo = tmp_path / "image"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    (repo / ".gitignore").write_text("hydra/grammar/gen/\n")
    (repo / "source.txt").write_text("original")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    if not same_revision:
        git(repo, "commit", "--allow-empty", "-m", "later revision")
    original = git(repo, "rev-parse", "HEAD")
    gen = repo / "hydra/grammar/gen"
    gen.mkdir(parents=True)
    for name in HYDRA_GENERATED:
        (repo / name).write_text("# Generated from grammar by ANTLR 4.8\n")
    (gen / "OverrideParserVisitor.py").write_text("unverified")
    (gen / "OverrideSecret.py").write_text("discard")
    (repo / "future_test.py").write_text("discard")
    expected = set(HYDRA_GENERATED[:-1]) if same_revision else set()

    workspace = RepoWorkspace(
        tmp_path / "run", repo, base, image_tag="fixture.facebookresearch_s_hydra-1:latest"
    )
    verify_clean_git_history(
        workspace.repo, base, forbidden_commits=() if same_revision else (original,)
    )
    assert export_and_verify_patch(workspace, "fixture").is_empty
    if same_revision:
        with pytest.raises(ValueError, match="read-only"):
            workspace.edit_file(HYDRA_GENERATED[0], "grammar", "changed")
        with pytest.raises(ValueError, match="read-only"):
            workspace.write_file(HYDRA_GENERATED[0], "changed")
    workspace.edit_file("source.txt", "original", "fix")
    patch = export_and_verify_patch(workspace, "fixture")
    assert patch.apply_verified and patch.changed_files == ("source.txt",)
    assert "hydra/grammar" not in patch.patch_text
    workspace.write_file(".gitignore", "")
    patch = export_and_verify_patch(workspace, "fixture")
    assert patch.apply_verified and not patch.added_files

    script = _build_swe_gym_runner_script(
        repo="facebookresearch/hydra",
        version="",
        base_commit=base,
        test_patch="",
        fallback_test_ids=(),
    )
    # Exercise only the grader's Git cleanup commands on the same inert image fixture.
    cleanup = script[
        script.index("clean_flags=(-fdx)") : script.index(
            "git apply --verbose /eval/candidate.patch"
        )
    ]
    subprocess.run(["bash", "-uc", cleanup], cwd=repo, check=True)
    for tree in (repo, workspace.repo, workspace.base_repo):
        assert not (tree / "future_test.py").exists()
        assert {p.relative_to(tree).as_posix() for p in (tree / "hydra").rglob("*.py")} == expected
