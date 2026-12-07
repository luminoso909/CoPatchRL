"""Targeted regression suite covering all 14 items (P0-01..P2-14) from Astra's review checklist."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from copatch_rl import cli
from copatch_rl.agent import Journal, run_episode
from copatch_rl.contracts import (
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    GraderResult,
    PatchArtifact,
    RunConfig,
    TaskSpec,
    TesterStatus,
)
from copatch_rl.execution import project as project_mod
from copatch_rl.execution.grader import (
    END_TEST_OUTPUT,
    START_TEST_OUTPUT,
    TEST_EXIT_CODE_PREFIX,
    build_swe_gym_test_command,
    grade_patch_in_container,
    parse_eval_log,
)
from copatch_rl.execution.project import (
    CheckResult,
    RepoWorkspace,
    SandboxError,
    dir_size_bytes,
    export_and_verify_patch,
    run_local_command,
    run_tester_verification,
    sanitize_git_history,
    verify_clean_git_history,
)
from copatch_rl.models.project import LocalQwen, Reply
from copatch_rl.pipelines import (
    load_sft_samples_jsonl,
    persist_group_trajectories,
    run_batch_evaluation,
    run_grpo_pipeline,
    run_stage2_preflight,
    task_list_sha256,
    verify_persisted_trajectories,
)
from copatch_rl.training.config import (
    GRPOSettings,
    HarnessSettings,
    ModelSettings,
    SFTSettings,
    TrainingSettings,
)
from copatch_rl.training.reward import reward_episode

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers_lib = pytest.importorskip("tokenizers")
pytest.importorskip("peft")

from copatch_rl.training import model_setup  # noqa: E402
from copatch_rl.training.grpo_adapter import (  # noqa: E402
    CheckpointMetrics,
    main_logprobs,
    parse_dev_checkpoint_metrics,
    sample_main_turn,
    select_best_checkpoint,
)
from copatch_rl.training.rollout import RolloutGroup, TrainingAdapter  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _make_git_repo(repo_dir: Path) -> tuple[str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.email", "test@copatch.local")
    _git(repo_dir, "config", "user.name", "CoPatch Test")
    (repo_dir / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    (repo_dir / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_mul_ok():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "buggy base")
    base_sha = _git(repo_dir, "rev-parse", "HEAD")

    _git(repo_dir, "checkout", "-b", "future-fix")
    (repo_dir / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    _git(repo_dir, "commit", "-am", "gold fix")
    ref_patch = _git(repo_dir, "diff", base_sha, "HEAD") + "\n"
    _git(repo_dir, "tag", "v-future")
    _git(repo_dir, "checkout", base_sha)
    return base_sha, ref_patch


def _make_task(
    instance_id: str,
    base_commit: str,
    ref_patch: str | None,
    *,
    split: str = "train",
    difficulty: Difficulty = Difficulty.EASY,
) -> TaskSpec:
    return TaskSpec(
        instance_id=instance_id,
        repo="demo/calc",
        base_commit=base_commit,
        problem_statement="Fix add(a, b) so it returns a + b.",
        split=split,  # type: ignore[arg-type]
        source="swe_gym_lite",
        image_tag=f"mock/{instance_id.lower()}:latest",
        difficulty=difficulty,
        difficulty_basis="patch_size",
        reference_patch=ref_patch,
        fail_to_pass=("test_calc.py::test_add",),
        pass_to_pass=("test_calc.py::test_mul_ok",),
    )


def _save_tiny_qwen3(model_dir: Path, *, hidden_size: int = 32, num_layers: int = 2) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "diagnosis:": 4,
        "fix": 5,
        "```yaml": 6,
        "steps:": 7,
        "searcher": 8,
        "coder": 9,
        "tester": 10,
        "```": 11,
        "system": 12,
        "user": 13,
        "assistant": 14,
        "bug": 15,
    }
    tok_backend = tokenizers_lib.Tokenizer(
        tokenizers_lib.models.WordLevel(vocab=vocab, unk_token="<unk>")
    )
    tok_backend.pre_tokenizer = tokenizers_lib.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant "
    )
    tokenizer.save_pretrained(model_dir)

    torch.manual_seed(77)
    model = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=hidden_size // 4,
            max_position_embeddings=512,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    model.save_pretrained(model_dir, safe_serialization=True)
    return model_dir


def _local_ws_factory(ws_root: Path, src_repo: Path):
    def _factory(task: TaskSpec, ep_id: str) -> RepoWorkspace:
        return RepoWorkspace(
            ws_root / ep_id,
            src_repo,
            task.base_commit,
            use_docker=False,
            command_runner=run_local_command,
        )

    return _factory


class _SimpleFixSub:
    name = "mock-sub-8b"

    def count_tokens(self, system: str, user: str) -> int:
        return 10

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        parsed = yaml.safe_load(user.split("\n## Steps\n", 1)[0])
        role = parsed["role"]
        if role == "coder":
            if "\nstep=" in user:
                return Reply(
                    json.dumps({"tool": "finish", "report": "Fixed add"}), self.name, 10, 5
                )
            return Reply(
                json.dumps(
                    {
                        "tool": "Edit",
                        "path": "calc.py",
                        "old_string": "return a - b",
                        "new_string": "return a + b",
                    }
                ),
                self.name,
                10,
                5,
            )
        if role == "tester":
            return Reply(
                json.dumps(
                    {
                        "tool": "finish",
                        "repro_script": "from calc import add\nassert add(2, 3) == 5\n",
                        "regression_targets": ["test_calc.py"],
                        "report": "Repro and regression passed",
                    }
                ),
                self.name,
                10,
                5,
            )
        return Reply(json.dumps({"tool": "finish", "report": f"{role} ok"}), self.name, 10, 5)

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        return [self.reply(s, u, max_tokens) for s, u in prompts]


def _calc_grader(patch: PatchArtifact) -> GraderResult:
    if not patch.apply_verified:
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="DELIVERY_FAULT",
            error_detail="unverified",
        )
    if patch.is_empty:
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="EMPTY_PATCH",
        )
    fixed = "return a + b" in patch.patch_text
    return GraderResult(
        instance_id=patch.instance_id,
        base_commit=patch.base_commit,
        patch_sha256=patch.patch_sha256,
        status="GRADED",
        f2p_passed=1 if fixed else 0,
        f2p_total=1,
        p2p_passed=1,
        p2p_total=1,
        no_regression_tests=False,
        resolved=fixed,
    )


# ---------------------------------------------------------------------------
# P0-01: Official container grader alignment & untrusted log classification
# ---------------------------------------------------------------------------
def test_p0_01_grader_upstream_commands_parsers_and_untrusted_logs() -> None:
    # 1. Upstream SWE-Gym commands for all 6 repos
    mypy_patch = (
        "diff --git a/test-data/unit/check-basic.test b/test-data/unit/check-basic.test\n"
        "@@ -1,2 +1,5 @@\n+[case testAlpha]\n+x: int = 1\n+[case testBeta]\n+y: str = 'a'\n"
    )
    _, mypy_cmd_15 = build_swe_gym_test_command(
        "python/mypy", "1.5", mypy_patch, fallback_test_ids=()
    )
    assert "pytest -n0 -rA -k" in mypy_cmd_15 and "testAlpha or testBeta" in mypy_cmd_15
    _, mypy_cmd_18 = build_swe_gym_test_command(
        "python/mypy", "1.8", mypy_patch, fallback_test_ids=()
    )
    assert "pytest -rA -k" in mypy_cmd_18 and "-n0" not in mypy_cmd_18

    _, moto_cmd = build_swe_gym_test_command(
        "getmoto/moto",
        "4.2",
        "diff --git a/tests/test_s3/test_s3.py b/tests/test_s3/test_s3.py\n",
        fallback_test_ids=(),
    )
    assert "pytest -n0 -rA" in moto_cmd and "tests/test_s3/test_s3.py" in moto_cmd

    conan_env, conan_cmd = build_swe_gym_test_command(
        "conan-io/conan",
        "2.0",
        "diff --git a/test/unittests/test_foo.py b/test/unittests/test_foo.py\n",
        fallback_test_ids=(),
    )
    assert any("PYTHONPATH" in line for line in conan_env) and "pytest -n0 -rA" in conan_cmd

    _, pyd_cmd = build_swe_gym_test_command(
        "pydantic/pydantic",
        "2.6",
        "diff --git a/tests/test_main.py b/tests/test_main.py\n",
        fallback_test_ids=(),
    )
    assert "console_output_style=classic" in pyd_cmd and "--no-header" in pyd_cmd

    _, hydra_cmd = build_swe_gym_test_command(
        "facebookresearch/hydra",
        "1.3",
        "diff --git a/tests/test_hydra.py b/tests/test_hydra.py\n",
        fallback_test_ids=(),
    )
    assert "pytest -rA --tb=long" in hydra_cmd

    _, dvc_cmd = build_swe_gym_test_command(
        "iterative/dvc",
        "3.0",
        "diff --git a/tests/unit/test_dvc.py b/tests/unit/test_dvc.py\n",
        fallback_test_ids=(),
    )
    assert "pytest -rA tests/unit/test_dvc.py" in dvc_cmd

    # 2. All upstream parsers (pydantic, matplotlib, pytest_options, pytest_v2, django, sympy)
    pyd_log = (
        f"{START_TEST_OUTPUT}\n"
        "\x1b[32mPASSED\x1b[0m tests/test_main.py::test_ok\n"
        "FAILED [0.02s] tests/test_main.py::test_bad - AssertionError\n"
        f"{END_TEST_OUTPUT}\n"
    )
    assert parse_eval_log(pyd_log, repo="pydantic/pydantic") == {
        "tests/test_main.py::test_ok": "PASSED",
        "tests/test_main.py::test_bad": "FAILED",
    }

    mpl_log = (
        f"{START_TEST_OUTPUT}\nPASSED tests/test_btn.py::test[MouseButton.LEFT]\n{END_TEST_OUTPUT}"
    )
    assert parse_eval_log(mpl_log, log_parser="parse_log_matplotlib") == {
        "tests/test_btn.py::test[1]": "PASSED"
    }

    v2_log = (
        f"{START_TEST_OUTPUT}\n"
        "\x1b[31mFAILED\x1b[0m astropy/tests/test_x.py::test_case[a b] - assert 1 == 2\n"
        "\x1b[32mPASSED\x1b[0m astropy/tests/test_x.py::test_ok\n"
        f"{END_TEST_OUTPUT}\n"
    )
    assert parse_eval_log(v2_log, log_parser="parse_log_astropy") == {
        "astropy/tests/test_x.py::test_case[a b]": "FAILED",
        "astropy/tests/test_x.py::test_ok": "PASSED",
    }

    opt_log = f"{START_TEST_OUTPUT}\nPASSED tests/test_req.py::test_get[opt1]\n{END_TEST_OUTPUT}"
    assert "tests/test_req.py::test_get[opt1]" in parse_eval_log(
        opt_log, log_parser="parse_log_requests"
    )

    sympy_log = (
        f"{START_TEST_OUTPUT}\ntest_add ok [OK]\ntest_mul F [FAIL]\ntest_err E\n{END_TEST_OUTPUT}"
    )
    assert parse_eval_log(sympy_log, log_parser="parse_log_sympy") == {
        "test_add": "PASSED",
        "test_mul": "FAILED",
        "test_err": "ERROR",
    }

    # 3. Untrusted logs -> INFRA_ERROR (never silently graded 0/N or entering reward)
    task = TaskSpec(
        instance_id="mypy__1",
        repo="python/mypy",
        base_commit="abc123",
        problem_statement="bug",
        split="train",
        source="swe_gym_lite",
        image_tag="xingyaoww/sweb.eval.x86_64.mypy_s_1:latest",
        difficulty=Difficulty.MEDIUM,
        difficulty_basis="patch_size",
        fail_to_pass=("tests/test_a.py::test_param[log(x",),
        pass_to_pass=("tests/test_a.py::test_skipped_p2p",),
    )
    patch = PatchArtifact(
        instance_id="mypy__1",
        base_commit="abc123",
        patch_text="diff --git a/x.py b/x.py\n+1\n",
        patch_sha256="sha1",
        is_empty=False,
        apply_verified=True,
    )

    # (a) START_TEST_OUTPUT present + pytest rc=4 usage/collection failure -> INFRA_ERROR
    rc4_out = (
        f"{START_TEST_OUTPUT}\n"
        "ERROR: usage: pytest [options]\npytest: error: unrecognized arguments: --bogus\n"
        f"{END_TEST_OUTPUT}\n{TEST_EXIT_CODE_PREFIX}4\n"
    )
    res_rc4 = grade_patch_in_container(task, patch, runner=lambda *_: CheckResult(4, rc4_out))
    assert res_rc4.status == "INFRA_ERROR"
    ep = EpisodeRecord(
        instance_id=task.instance_id,
        run_id="r",
        episode_id="e1",
        root_session_id="e1-main",
        experiment_group=ExperimentGroup.B4,
        policy_version="v1",
        base_commit="abc123",
        ended_by=ErrorCode.MAX_TURNS_REACHED,
        patch=patch,
    )
    scored_rc4 = reward_episode(ep, task.difficulty, lambda _: res_rc4)
    assert scored_rc4.reward is None

    # (b) Missing END_TEST_OUTPUT -> INFRA_ERROR
    res_trunc = grade_patch_in_container(
        task, patch, runner=lambda *_: CheckResult(1, f"{START_TEST_OUTPUT}\nPASSED foo\n")
    )
    assert res_trunc.status == "INFRA_ERROR"

    # (c) Non-zero exit code with only PASSED statuses (inconsistent / spoofed) -> INFRA_ERROR
    spoof_out = (
        f"{START_TEST_OUTPUT}\nPASSED tests/test_a.py::test_param[log(x)]\n"
        f"{END_TEST_OUTPUT}\n{TEST_EXIT_CODE_PREFIX}2\n"
    )
    assert (
        grade_patch_in_container(task, patch, runner=lambda *_: CheckResult(2, spoof_out)).status
        == "INFRA_ERROR"
    )

    # (d) Real failure -> GRADED 0/N (not INFRA_ERROR)
    real_fail = (
        f"{START_TEST_OUTPUT}\nFAILED tests/test_a.py::test_param[log(x)] - AssertionError\n"
        "PASSED tests/test_a.py::test_skipped_p2p\n"
        f"{END_TEST_OUTPUT}\n{TEST_EXIT_CODE_PREFIX}1\n"
    )
    res_fail = grade_patch_in_container(task, patch, runner=lambda *_: CheckResult(1, real_fail))
    assert res_fail.status == "GRADED" and res_fail.f2p_passed == 0 and not res_fail.resolved

    # (e) Truncated parametrized prefix match + P2P SKIPPED counts as maintained -> resolved=True
    real_pass = (
        f"{START_TEST_OUTPUT}\nPASSED tests/test_a.py::test_param[log(x) + 1]\n"
        "SKIPPED tests/test_a.py::test_skipped_p2p\n"
        f"{END_TEST_OUTPUT}\n{TEST_EXIT_CODE_PREFIX}0\n"
    )
    res_pass = grade_patch_in_container(task, patch, runner=lambda *_: CheckResult(0, real_pass))
    assert res_pass.status == "GRADED" and res_pass.resolved is True
    assert res_pass.f2p_passed == 1 and res_pass.p2p_passed == 1

    # (f) Legal empty patch -> EMPTY_PATCH without calling runner
    empty = patch.model_copy(update={"patch_text": "", "is_empty": True})
    res_empty = grade_patch_in_container(
        task, empty, runner=lambda *_: pytest.fail("runner must not be called for empty patch")
    )
    assert res_empty.status == "EMPTY_PATCH"


# ---------------------------------------------------------------------------
# P0-02: Strict eval resume identity & dynamic LocalQwen.name
# ---------------------------------------------------------------------------
def test_p0_02_eval_resume_identity_mismatch_and_dynamic_local_qwen_name(tmp_path: Path) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    tasks_a = [_make_task("demo__1", base_sha, ref_patch, split="dev")]
    tasks_b = [_make_task("demo__2", base_sha, ref_patch, split="dev")]

    # Verify LocalQwen.name and adapter_state() dynamically track set_adapter_enabled()
    model_dir = _save_tiny_qwen3(tmp_path / "tiny_base", hidden_size=16, num_layers=1)
    settings = TrainingSettings(model=ModelSettings(dtype="float32", rank=2, alpha=4))
    peft_model, tok, _ = model_setup.prepare_sft_training(settings, model_dir, device="cpu")
    adapter_dir = tmp_path / "b3_sft_lora"
    local_main = LocalQwen.from_loaded(
        peft_model,
        tok,
        name=str(adapter_dir),
        base_name=str(model_dir),
        adapter_path=adapter_dir,
        adapter_enabled=True,
        has_adapter=True,
    )
    assert local_main.name == str(adapter_dir)
    assert local_main.adapter_state()["adapter_enabled"] is True
    local_main.set_adapter_enabled(False)
    assert local_main.name == str(model_dir)
    assert local_main.adapter_state()["adapter_enabled"] is False

    # Use deterministic scripted main with dynamic adapter_state for fast batch resume tests
    class _ToggleMain:
        def __init__(self, enabled: bool) -> None:
            self.enabled = enabled
            self.calls = 0
            self.base = "/models/base_1.7b"

        @property
        def name(self) -> str:
            return "/models/b3_lora" if self.enabled else "/models/base_1.7b"

        def adapter_state(self) -> dict[str, object]:
            return {
                "base_path": self.base,
                "adapter_path": "/models/b3_lora",
                "adapter_enabled": self.enabled,
                "active_model_id": self.name,
            }

        def count_tokens(self, system: str, user: str) -> int:
            return 10

        def reply(self, system: str, user: str, max_tokens: int) -> Reply:
            self.calls += 1
            dag = (
                "diagnosis: fix add.\n```yaml\nsteps:\n"
                "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
                "  - step: 2\n    agents:\n      - agent: coder\n        ref: [searcher]\n"
                "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
            )
            return Reply(dag, self.name, 10, 20)

        def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
            return [self.reply(s, u, max_tokens) for s, u in prompts]

    ws_factory = _local_ws_factory(tmp_path / "ws", src_repo)
    out_dir = tmp_path / "eval_b2"
    main_b2 = _ToggleMain(enabled=False)
    cfg_b2 = RunConfig(experiment_group=ExperimentGroup.B2, mode="local", policy_version="b2-dev")

    rep1 = run_batch_evaluation(
        tasks_a,
        config=cfg_b2,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        main_model=main_b2,
        grade=_calc_grader,
        output_dir=out_dir,
        resume=True,
    )
    assert main_b2.calls == 1
    assert rep1["run_identity"]["main_model_id"] == "/models/base_1.7b"  # type: ignore[index]
    assert rep1["run_identity"]["adapter_enabled"] is False  # type: ignore[index]

    # 1. Identical resume skips completed tasks (0 new calls)
    run_batch_evaluation(
        tasks_a,
        config=cfg_b2,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        main_model=main_b2,
        grade=_calc_grader,
        output_dir=out_dir,
        resume=True,
    )
    assert main_b2.calls == 1

    # 2. Mismatched experiment group (B2 -> B4) rejected
    cfg_b4 = RunConfig(experiment_group=ExperimentGroup.B4, mode="local", policy_version="b4-dev")
    with pytest.raises(ValueError, match="mismatched run identity"):
        run_batch_evaluation(
            tasks_a,
            config=cfg_b4,
            workspace_factory=ws_factory,
            sub_model=_SimpleFixSub(),
            main_model=main_b2,
            grade=_calc_grader,
            output_dir=out_dir,
            resume=True,
        )

    # 3. Toggled adapter_enabled (False -> True) rejected
    main_b3 = _ToggleMain(enabled=True)
    with pytest.raises(ValueError, match="adapter_enabled"):
        run_batch_evaluation(
            tasks_a,
            config=cfg_b2,
            workspace_factory=ws_factory,
            sub_model=_SimpleFixSub(),
            main_model=main_b3,
            grade=_calc_grader,
            output_dir=out_dir,
            resume=True,
        )

    # 4. Different task list rejected
    with pytest.raises(ValueError, match="task_ids_sha256"):
        run_batch_evaluation(
            tasks_b,
            config=cfg_b2,
            workspace_factory=ws_factory,
            sub_model=_SimpleFixSub(),
            main_model=main_b2,
            grade=_calc_grader,
            output_dir=out_dir,
            resume=True,
        )

    for field, cfg, tasks in (
        ("policy_version", cfg_b2.model_copy(update={"policy_version": "new"}), tasks_a),
        ("task_split", cfg_b2, [tasks_a[0].model_copy(update={"split": "train"})]),
        ("base_model_id", cfg_b2, tasks_a),
    ):
        if field == "base_model_id":
            main_b2.base = "/models/different_base"
        with pytest.raises(ValueError, match=field):
            run_batch_evaluation(
                tasks,
                config=cfg,
                main_model=main_b2,
                sub_model=_SimpleFixSub(),
                workspace_factory=ws_factory,
                grade=_calc_grader,
                output_dir=out_dir,
            )
    assert main_b2.calls == 1

    # 5. Missing run_identity.json alongside existing episodes.jsonl rejected
    (out_dir / "run_identity.json").unlink()
    with pytest.raises(ValueError, match="without run_identity.json"):
        run_batch_evaluation(
            tasks_a,
            config=cfg_b2,
            workspace_factory=ws_factory,
            sub_model=_SimpleFixSub(),
            main_model=main_b2,
            grade=_calc_grader,
            output_dir=out_dir,
            resume=True,
        )


# ---------------------------------------------------------------------------
def test_p0_02_fresh_training_reevaluates_dev_with_new_weights(tmp_path: Path) -> None:
    src = tmp_path / "src"
    sha, patch = _make_git_repo(src)
    b3 = _save_tiny_qwen3(tmp_path / "b3", hidden_size=16, num_layers=1)
    train = [_make_task("train__1", sha, patch)]
    dev = [_make_task("dev__1", sha, patch, split="dev")]
    out = tmp_path / "wave4"
    calls = {"train__1": 0, "dev__1": 0}

    def forbid_commands(*args, **kwargs):
        raise AssertionError("The 6-token toy Main cannot produce an executable DAG")

    def workspace(task: TaskSpec, ep_id: str) -> RepoWorkspace:
        return RepoWorkspace(tmp_path / "ws" / ep_id, src, sha, command_runner=forbid_commands)

    def toy_grade(candidate: PatchArtifact) -> GraderResult:
        # Alternate toy rewards to exercise a real optimizer step, without running candidates.
        calls[candidate.instance_id] += 1
        passed = calls[candidate.instance_id] % 2
        return GraderResult(
            instance_id=candidate.instance_id,
            base_commit=sha,
            patch_sha256=candidate.patch_sha256,
            status="GRADED",
            f2p_passed=passed,
            f2p_total=1,
            p2p_passed=1,
            p2p_total=1,
            resolved=bool(passed),
        )

    def train_once(lr: float, dev_tasks: list[TaskSpec]) -> dict[str, object]:
        return run_grpo_pipeline(
            train,
            dev_tasks,
            b3_merged_path=b3,
            b3_dev_metrics=CheckpointMetrics("b3", 0, 0.0, 0.0),
            settings=TrainingSettings(
                model=ModelSettings(dtype="float32", rank=2, alpha=4),
                grpo=GRPOSettings(learning_rate=lr, dev_eval_every_updates=1),
                harness=HarnessSettings(max_turns=1, main_max_tokens=6),
            ),
            workspace_factory=workspace,
            sub_model=_SimpleFixSub(),
            grade=toy_grade,
            output_dir=out,
            device="cpu",
            max_groups=1,
            resume=False,
        )

    with pytest.raises(ValueError, match="split=dev"):
        train_once(1e-5, train)
    adapters = []
    for expected_count, lr in enumerate((1e-5, 2e-3), 1):
        assert train_once(lr, dev)["updates_completed"] == 1
        assert calls["dev__1"] == expected_count
        adapter_file = out / "checkpoints/b4-u0001/adapter_model.safetensors"
        adapters.append(hashlib.sha256(adapter_file.read_bytes()).hexdigest())
    assert adapters[0] != adapters[1]


# ---------------------------------------------------------------------------
# P0-03: Mandatory Docker isolation (no silent host fallback)
# ---------------------------------------------------------------------------
def test_p0_03_docker_only_cli_and_workspace_no_host_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src_repo = tmp_path / "src"
    base_sha, _ = _make_git_repo(src_repo)
    issue_file = tmp_path / "issue.txt"
    issue_file.write_text("Fix add()", encoding="utf-8")

    host_calls: list[list[str]] = []

    def _spy_host(*args: object, **kwargs: object) -> CheckResult:
        host_calls.append([str(args[0])])
        raise AssertionError("Host execution must never be invoked!")

    monkeypatch.setattr(project_mod, "run_local_command", _spy_host)

    # 1. copatch run without --image fails argument parsing with 0 host calls
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "run",
                "--repo",
                str(src_repo),
                "--base-commit",
                base_sha,
                "--issue-file",
                str(issue_file),
                "--group",
                "b0",
            ]
        )
    assert exc_info.value.code != 0
    assert host_calls == []

    # 2. RepoWorkspace defaults to Docker; use_docker=False without runner raises SandboxError
    ws_no_docker = RepoWorkspace(tmp_path / "ws_bad", src_repo, base_sha, use_docker=False)
    with pytest.raises(SandboxError, match="must run inside Docker"):
        ws_no_docker.run_command(["python", "-V"])
    assert host_calls == []

    # 3. Default RepoWorkspace(use_docker=True) invokes ONLY Docker runner
    docker_calls: list[tuple[list[str], str]] = []

    def _spy_docker(
        command: list[str],
        repo_dir: Path,
        tmp_dir: Path,
        *,
        image: str,
        timeout: int = 120,
        readonly_repo: bool = True,
    ) -> CheckResult:
        docker_calls.append((list(command), image))
        return CheckResult(0, "ok-from-docker")

    monkeypatch.setattr(project_mod, "run_in_docker", _spy_docker)
    ws_docker = RepoWorkspace(tmp_path / "ws_ok", src_repo, base_sha, image_tag="toy/python:3.11")
    assert ws_docker.use_docker is True
    res = ws_docker.run_command(["python", "-V"])
    assert res.returncode == 0 and res.output == "ok-from-docker"
    assert docker_calls == [(["python", "-V"], "toy/python:3.11")]
    assert host_calls == []

    # 4. Missing Docker image on copatch run aborts cleanly before execution (exit code != 0)
    monkeypatch.setattr(
        cli,
        "verify_docker_image_available",
        lambda img: (_ for _ in ()).throw(SandboxError(f"missing image {img}")),
    )
    rc_missing = cli.main(
        [
            "run",
            "--repo",
            str(src_repo),
            "--base-commit",
            base_sha,
            "--image",
            "missing/image:latest",
            "--issue-file",
            str(issue_file),
            "--group",
            "b0",
        ]
    )
    assert rc_missing != 0
    assert "missing image missing/image:latest" in capsys.readouterr().err
    assert host_calls == []


# ---------------------------------------------------------------------------
# P0-04: Reject linked git worktrees / external alternates without mutating origin
# ---------------------------------------------------------------------------
def test_p0_04_linked_worktree_rejected_without_mutating_origin_repo(tmp_path: Path) -> None:
    origin = tmp_path / "main_origin"
    base_sha, _ = _make_git_repo(origin)
    _git(origin, "checkout", "future-fix")

    head_before = _git(origin, "rev-parse", "HEAD")
    refs_before = _git(origin, "show-ref")
    tags_before = _git(origin, "tag", "-l")

    linked_wt = tmp_path / "linked_wt"
    _git(origin, "worktree", "add", "--detach", str(linked_wt), base_sha)
    assert (linked_wt / ".git").is_file()

    # 1. RepoWorkspace rejects linked worktree before copying or sanitizing
    with pytest.raises(SandboxError, match="non-standalone .git"):
        RepoWorkspace(
            tmp_path / "ws_wt",
            linked_wt,
            base_sha,
            use_docker=False,
            command_runner=run_local_command,
        )

    # 2. Direct sanitize_git_history rejects linked worktree
    with pytest.raises(SandboxError, match="non-standalone .git"):
        sanitize_git_history(linked_wt, base_sha)

    # 3. Main origin repo HEAD, branches, tags, and refs are 100% untouched!
    assert _git(origin, "rev-parse", "HEAD") == head_before
    assert _git(origin, "show-ref") == refs_before
    assert _git(origin, "tag", "-l") == tags_before

    # 4. External objects/info/alternates is also rejected
    alt_repo = tmp_path / "alt_repo"
    shutil.copytree(origin, alt_repo)
    alt_file = alt_repo / ".git" / "objects" / "info" / "alternates"
    alt_file.parent.mkdir(parents=True, exist_ok=True)
    alt_file.write_text(str((origin / ".git" / "objects").resolve()) + "\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="alternates"):
        sanitize_git_history(alt_repo, base_sha)

    # 5. Standalone copy still sanitizes future history cleanly and passes real apply check
    ws_clean = RepoWorkspace(
        tmp_path / "ws_clean",
        origin,
        base_sha,
        sanitize=True,
        use_docker=False,
        command_runner=run_local_command,
    )
    verify_clean_git_history(ws_clean.repo, base_sha, forbidden_commits=(head_before,))
    ws_clean.edit_file("calc.py", "return a - b", "return a + b")
    art = export_and_verify_patch(ws_clean, "demo__1")
    assert art.apply_verified and not art.is_empty
    assert _git(origin, "show-ref") == refs_before


# ---------------------------------------------------------------------------
# P0-05: Strict Stage 2 preflight gate (2E/2M/2H, gold patch, non-zero F2P, 0 faults)
# ---------------------------------------------------------------------------
def test_p0_05_stage2_preflight_strict_gate_and_failure_reasons(tmp_path: Path) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    model_dir = _save_tiny_qwen3(tmp_path / "tiny_qwen3", hidden_size=16, num_layers=1)
    ws_factory = _local_ws_factory(tmp_path / "ws", src_repo)
    settings = TrainingSettings(
        model=ModelSettings(dtype="float32", rank=2, alpha=4),
        sft=SFTSettings(epochs=1),
        grpo=GRPOSettings(completion_budget=64, dev_eval_every_updates=1),
        harness=HarnessSettings(max_turns=1, main_max_tokens=6, sub_max_tokens=256),
    )

    tiers = (
        Difficulty.EASY,
        Difficulty.EASY,
        Difficulty.MEDIUM,
        Difficulty.MEDIUM,
        Difficulty.HARD,
        Difficulty.HARD,
    )
    valid_smoke = [
        _make_task(f"s__{i}", base_sha, ref_patch, difficulty=diff)
        for i, diff in enumerate(tiers, 1)
    ]

    # 1. All-zero B0 F2P -> FAIL
    def _zero_b0_grader(patch: PatchArtifact) -> GraderResult:
        if patch.is_empty:
            return _calc_grader(patch)
        # Allow gold calibration patch (contains exact diff) only on stage2-cal-gold?
        # Easier: pass gold on s__1 only once, fail all B0 episodes
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="GRADED",
            f2p_passed=0,
            f2p_total=1,
            p2p_passed=1,
            p2p_total=1,
            resolved=False,
        )

    rep_zero = run_stage2_preflight(
        valid_smoke,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_zero_b0_grader,
        base_model_path=model_dir,
        settings=settings,
        output_dir=tmp_path / "s2_zero",
    )
    assert rep_zero["all_engineering_checks_passed"] is False
    assert any("0 tasks with non-zero F2P" in r for r in rep_zero["failure_reasons"])  # type: ignore[union-attr]

    # 2. Missing difficulty tier (all EASY) -> FAIL
    bad_strat = [
        _make_task(f"e__{i}", base_sha, ref_patch, difficulty=Difficulty.EASY) for i in range(6)
    ]
    rep_strat = run_stage2_preflight(
        bad_strat,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_calc_grader,
        base_model_path=model_dir,
        settings=settings,
        output_dir=tmp_path / "s2_strat",
    )
    assert rep_strat["all_engineering_checks_passed"] is False
    assert any("2E/2M/2H" in r for r in rep_strat["failure_reasons"])  # type: ignore[union-attr]

    # 3. Missing reference_patch -> FAIL
    no_ref_smoke = [valid_smoke[0].model_copy(update={"reference_patch": None}), *valid_smoke[1:]]
    rep_noref = run_stage2_preflight(
        no_ref_smoke,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_calc_grader,
        base_model_path=model_dir,
        settings=settings,
        output_dir=tmp_path / "s2_noref",
    )
    assert rep_noref["all_engineering_checks_passed"] is False
    assert any("missing reference_patch" in r for r in rep_noref["failure_reasons"])  # type: ignore[union-attr]

    # 4. B0 INFRA_ERROR receipt -> FAIL
    seen_nonempty = {"n": 0}

    def _infra_once_grader(patch: PatchArtifact) -> GraderResult:
        if patch.is_empty:
            return _calc_grader(patch)
        seen_nonempty["n"] += 1
        if seen_nonempty["n"] == 2:
            return GraderResult(
                instance_id=patch.instance_id,
                base_commit=patch.base_commit,
                patch_sha256=patch.patch_sha256,
                status="INFRA_ERROR",
                error_detail="container crash",
            )
        return _calc_grader(patch)

    rep_infra = run_stage2_preflight(
        valid_smoke,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_infra_once_grader,
        base_model_path=model_dir,
        settings=settings,
        output_dir=tmp_path / "s2_infra",
    )
    assert rep_infra["all_engineering_checks_passed"] is False
    assert any("INFRA_ERROR/DELIVERY_FAULT" in r for r in rep_infra["failure_reasons"])  # type: ignore[union-attr]

    # 5. Full valid 2E/2M/2H + gold resolve + non-zero F2P + G=4 disk verification -> PASS
    rep_ok = run_stage2_preflight(
        valid_smoke,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_calc_grader,
        base_model_path=model_dir,
        settings=settings,
        output_dir=tmp_path / "s2_ok",
    )
    assert rep_ok["all_engineering_checks_passed"] is True
    assert rep_ok["failure_reasons"] == []
    assert rep_ok["item3_temp_lora_g4"]["persisted_trajectory_verified"] is True  # type: ignore[index]


# ---------------------------------------------------------------------------
# P1-06: Teacher EMPTY_PATCH handling, crash backfill, and zero-dup dedup
# ---------------------------------------------------------------------------
def test_p1_06_teacher_empty_patch_handling_crash_backfill_and_dedup(tmp_path: Path) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    tasks = [
        _make_task("empty__1", base_sha, ref_patch, split="train"),
        _make_task("fixed__2", base_sha, ref_patch, split="train"),
    ]
    ws_factory = _local_ws_factory(tmp_path / "ws", src_repo)

    class _TeacherMain:
        name = "teacher-main"

        def __init__(self) -> None:
            self.calls = 0

        def count_tokens(self, system: str, user: str) -> int:
            return 10

        def reply(self, system: str, user: str, max_tokens: int) -> Reply:
            self.calls += 1
            dag = (
                "diagnosis: route S->C->T.\n```yaml\nsteps:\n"
                "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
                "  - step: 2\n    agents:\n      - agent: coder\n        ref: [searcher]\n"
                "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
            )
            return Reply(dag, self.name, 10, 20)

        def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
            return [self.reply(s, u, max_tokens) for s, u in prompts]

    class _ConditionalSub(_SimpleFixSub):
        def reply(self, system: str, user: str, max_tokens: int) -> Reply:
            parsed = yaml.safe_load(user.split("\n## Steps\n", 1)[0])
            if parsed["issue"]["instance_id"] == "empty__1" and parsed["role"] == "coder":
                return Reply(json.dumps({"tool": "finish", "report": "no edit"}), self.name, 10, 5)
            return super().reply(system, user, max_tokens)

    teacher = _TeacherMain()
    sft_path = tmp_path / "teacher_sft.jsonl"
    out_dir = tmp_path / "teacher_run"
    cfg = RunConfig(experiment_group=ExperimentGroup.B3, mode="local", policy_version="teacher")

    # Simulate crash immediately AFTER fixed__2 episode is persisted to episodes.jsonl,
    # BEFORE SFT extraction runs!
    def _crash_on_second(ep: EpisodeRecord) -> None:
        if ep.instance_id == "fixed__2":
            raise RuntimeError("simulated crash before SFT write")

    with pytest.raises(RuntimeError, match="simulated crash before SFT write"):
        run_batch_evaluation(
            tasks,
            config=cfg,
            workspace_factory=ws_factory,
            sub_model=_ConditionalSub(),
            main_model=teacher,
            grade=_calc_grader,
            output_dir=out_dir,
            harness=HarnessSettings(max_turns=1),
            extract_sft_path=sft_path,
            on_after_episode_persisted=_crash_on_second,
        )

    # Both episodes persisted (including EMPTY_PATCH without ValidationError), SFT not written yet
    ep_lines = (out_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ep_lines) == 2
    assert not sft_path.exists() or len(load_sft_samples_jsonl(sft_path)) == 0
    calls_at_crash = teacher.calls

    # Resume backfills the missing GRADED sample with 0 new model calls and skips EMPTY_PATCH
    rep_resume = run_batch_evaluation(
        tasks,
        config=cfg,
        workspace_factory=ws_factory,
        sub_model=_ConditionalSub(),
        main_model=teacher,
        grade=_calc_grader,
        output_dir=out_dir,
        harness=HarnessSettings(max_turns=1),
        extract_sft_path=sft_path,
        resume=True,
    )
    assert teacher.calls == calls_at_crash
    assert rep_resume["completed"] == 2
    samples_after_resume = load_sft_samples_jsonl(sft_path)
    assert len(samples_after_resume) == 1
    assert samples_after_resume[0].instance_id == "fixed__2"
    assert samples_after_resume[0].score_status == "graded"

    # Re-running resume produces zero duplicates
    run_batch_evaluation(
        tasks,
        config=cfg,
        workspace_factory=ws_factory,
        sub_model=_ConditionalSub(),
        main_model=teacher,
        grade=_calc_grader,
        output_dir=out_dir,
        harness=HarnessSettings(max_turns=1),
        extract_sft_path=sft_path,
        resume=True,
    )
    assert len(load_sft_samples_jsonl(sft_path)) == 1


# ---------------------------------------------------------------------------
# P1-07: Tester anti-spoofing, real pass counts, and regression_targets
# ---------------------------------------------------------------------------
def test_p1_07_tester_real_pass_count_and_untrusted_command_blocking(tmp_path: Path) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    task = _make_task("demo__t", base_sha, ref_patch)

    # Direct verification checks
    ws = RepoWorkspace(
        tmp_path / "ws_direct",
        src_repo,
        base_sha,
        use_docker=False,
        command_runner=run_local_command,
    )
    ws.edit_file("calc.py", "return a - b", "return a + b")
    repro = "from calc import add\nassert add(2, 3) == 5\n"

    # 1. Valid targets -> REPRO_VERIFIED_PASS
    ok_rep = run_tester_verification(ws, repro_script=repro, regression_targets=["test_calc.py"])
    assert ok_rep.status == TesterStatus.REPRO_VERIFIED_PASS

    # 2. Empty / nonexistent targets -> NO_TESTS_COLLECTED
    empty_rep = run_tester_verification(ws, repro_script=repro, regression_targets=[])
    assert empty_rep.status == TesterStatus.NO_TESTS_COLLECTED

    # 3. Direct non-pytest command exiting 0 with 0 passed tests -> NO_TESTS_COLLECTED
    noop_rep = run_tester_verification(ws, repro_script=repro, regression_cmd=["true"])
    assert noop_rep.status == TesterStatus.NO_TESTS_COLLECTED

    # 4. End-to-end episode: Turn 1 malicious tester tries python -c "print('1 passed')" ->
    #    blocked as NO_TESTS_COLLECTED (NO early stop!); Turn 2 real target -> early stop!
    ws_ep = RepoWorkspace(
        tmp_path / "ws_ep",
        src_repo,
        base_sha,
        use_docker=False,
        command_runner=run_local_command,
    )

    class _SpoofingTesterSub(_SimpleFixSub):
        def __init__(self) -> None:
            self.tester_turn = 0

        def reply(self, system: str, user: str, max_tokens: int) -> Reply:
            parsed = yaml.safe_load(user.split("\n## Steps\n", 1)[0])
            if parsed["role"] == "coder":
                if parsed["turn"] == 1 and "\nstep=" not in user:
                    return super().reply(system, user, max_tokens)
                return Reply(json.dumps({"tool": "finish", "report": "done"}), self.name, 10, 5)
            if parsed["role"] == "tester":
                self.tester_turn += 1
                if self.tester_turn == 1:
                    return Reply(
                        json.dumps(
                            {
                                "tool": "finish",
                                "repro_script": repro,
                                "regression_cmd": ["python", "-c", "print('1 passed')"],
                                "report": "attempted spoof",
                            }
                        ),
                        self.name,
                        10,
                        5,
                    )
                return Reply(
                    json.dumps(
                        {
                            "tool": "finish",
                            "repro_script": repro,
                            "regression_targets": ["test_calc.py"],
                            "report": "real regression passed",
                        }
                    ),
                    self.name,
                    10,
                    5,
                )
            return super().reply(system, user, max_tokens)

    res = run_episode(
        task,
        RunConfig(experiment_group=ExperimentGroup.B0, policy_version="b0"),
        ws_ep,
        sub_model=_SpoofingTesterSub(),
        episode_id="ep-spoof",
        run_id="r-spoof",
        harness=HarnessSettings(max_turns=2),
    )
    assert len(res.episode.turns) == 2
    assert res.episode.turns[0].tester_status == TesterStatus.NO_TESTS_COLLECTED
    assert res.episode.turns[0].early_stopped is False
    assert res.episode.turns[1].tester_status == TesterStatus.REPRO_VERIFIED_PASS
    assert res.episode.ended_by == ErrorCode.EARLY_STOPPED


# ---------------------------------------------------------------------------
# P1-08: Worker shared view strips unreferenced node_reports
# ---------------------------------------------------------------------------
def test_p1_08_worker_shared_view_strips_unreferenced_node_reports(tmp_path: Path) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    task = _make_task("demo__iso", base_sha, ref_patch)

    planner_secret = "UNIQUE_PLANNER_SECRET_BLUEPRINT_98765"
    coder_self_note = "CODER_TURN1_SELF_NOTE_43210"

    dag_t1 = (
        "diagnosis: Turn 1 plan and code.\n```yaml\nsteps:\n"
        "  - step: 1\n    agents:\n      - agent: planner\n        ref: []\n"
        "  - step: 2\n    agents:\n      - agent: coder\n        ref: [planner]\n"
        "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
    )
    dag_t2_no_ref = (
        "diagnosis: Turn 2 coder without prev.planner.\n```yaml\nsteps:\n"
        "  - step: 1\n    agents:\n      - agent: coder\n        ref: []\n"
        "  - step: 2\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
    )
    dag_t2_with_ref = (
        "diagnosis: Turn 2 coder WITH prev.planner.\n```yaml\nsteps:\n"
        "  - step: 1\n    agents:\n      - agent: coder\n        ref: [prev.planner]\n"
        "  - step: 2\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
    )

    def _run_case(t2_dag: str, subdir: str) -> tuple[dict[str, object], dict[str, object]]:
        ws = RepoWorkspace(
            tmp_path / subdir,
            src_repo,
            base_sha,
            use_docker=False,
            command_runner=run_local_command,
        )
        main_prompts: list[dict[str, object]] = []
        coder_prompts: list[dict[str, object]] = []

        class _Main:
            name = "main-iso"
            idx = 0

            def count_tokens(self, system: str, user: str) -> int:
                return 10

            def reply(self, system: str, user: str, max_tokens: int) -> Reply:
                main_prompts.append(json.loads(user))
                self.idx += 1
                return Reply(dag_t1 if self.idx == 1 else t2_dag, self.name, 10, 20)

            def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
                return [self.reply(s, u, max_tokens) for s, u in prompts]

        class _Sub:
            name = "sub-iso"

            def count_tokens(self, system: str, user: str) -> int:
                return 10

            def reply(self, system: str, user: str, max_tokens: int) -> Reply:
                parsed = yaml.safe_load(user.split("\n## Steps\n", 1)[0])
                role = parsed["role"]
                if role == "planner":
                    return Reply(
                        json.dumps({"tool": "finish", "report": planner_secret}), self.name, 10, 5
                    )
                if role == "coder":
                    coder_prompts.append(parsed)
                    return Reply(
                        json.dumps({"tool": "finish", "report": coder_self_note}),
                        self.name,
                        10,
                        5,
                    )
                return Reply(
                    json.dumps({"tool": "finish", "repro_script": "assert True\n", "report": "t"}),
                    self.name,
                    10,
                    5,
                )

            def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
                return [self.reply(s, u, max_tokens) for s, u in prompts]

        run_episode(
            task,
            RunConfig(experiment_group=ExperimentGroup.B3, policy_version="iso"),
            ws,
            sub_model=_Sub(),
            main_model=_Main(),
            episode_id=f"ep-{subdir}",
            run_id="r-iso",
            harness=HarnessSettings(max_turns=2),
        )
        return coder_prompts[1], main_prompts[1]

    coder_t2_no_ref, main_t2 = _run_case(dag_t2_no_ref, "case_no_ref")
    # Main still sees full node_reports
    assert planner_secret in json.dumps(main_t2["history_views"])
    # Unreferenced worker MUST NOT receive planner's secret or node_reports!
    assert planner_secret not in json.dumps(coder_t2_no_ref)
    assert "node_reports" not in coder_t2_no_ref["previous_view"]  # type: ignore[operator]
    # Shared status fields and coder's own self_memory ARE preserved
    assert "tester_status" in coder_t2_no_ref["previous_view"]  # type: ignore[operator]
    assert "tester_summary" in coder_t2_no_ref["previous_view"]  # type: ignore[operator]
    assert "diff_stat" in coder_t2_no_ref["previous_view"]  # type: ignore[operator]
    assert any(coder_self_note in item for item in coder_t2_no_ref["self_memory"])  # type: ignore[union-attr]

    coder_t2_with_ref, _ = _run_case(dag_t2_with_ref, "case_with_ref")
    assert coder_t2_with_ref["cross_turn_refs"]["prev.planner"]["status"] == "ok"  # type: ignore[index]
    assert planner_secret in coder_t2_with_ref["cross_turn_refs"]["prev.planner"]["report"]  # type: ignore[index]
    assert any(coder_self_note in item for item in coder_t2_with_ref["self_memory"])  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# P1-09: Exact input + concurrent in-flight token budget reservation
# ---------------------------------------------------------------------------
def test_p1_09_exact_input_and_concurrent_inflight_budget_reservation(tmp_path: Path) -> None:
    class _FixedCountModel:
        def __init__(self, input_tokens: int) -> None:
            self.name = "fixed-count"
            self._input = input_tokens

        def count_tokens(self, system: str, user: str) -> int:
            return self._input

        def reply(self, system: str, user: str, max_tokens: int) -> Reply:
            return Reply("x", self.name, self._input, max_tokens)

        def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
            return [self.reply(s, u, max_tokens) for s, u in prompts]

    # 1. Single call: budget=20, input=10 -> max granted output is strictly 10
    j1 = Journal(tmp_path / "j1", task_token_budget=20)
    (tmp_path / "j1").mkdir()
    m10 = _FixedCountModel(10)
    with j1.reserve_call(m10, "sys", "usr", max_output_tokens=100) as granted:
        assert granted == 10
        j1.generate(m10, [("searcher", "sys", "usr")], granted)
    assert j1.total_tokens_used == 20

    # 2. Two concurrent readonly threads competing for budget=20 with input=6 each -> total <= 20
    j2 = Journal(tmp_path / "j2", task_token_budget=20)
    (tmp_path / "j2").mkdir()
    m6 = _FixedCountModel(6)
    barrier = threading.Barrier(2)
    granted_limits: list[int] = []

    def _worker(role: str) -> None:
        barrier.wait(timeout=5)
        with j2.reserve_call(m6, "sys", "usr", max_output_tokens=10, concurrent_siblings=2) as lim:
            granted_limits.append(lim)
            time.sleep(0.05)  # hold reservation while sibling reserves concurrently
            j2.generate(m6, [(role, "sys", "usr")], lim)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_worker, "searcher")
        f2 = pool.submit(_worker, "reviewer")
        f1.result()
        f2.result()

    assert len(granted_limits) == 2
    assert all(lim == 4 for lim in granted_limits)
    assert j2.total_tokens_used == 20 <= j2.task_token_budget


# ---------------------------------------------------------------------------
# P1-10: Dev coverage denominator reporting & strict checkpoint selection
# ---------------------------------------------------------------------------
def test_p1_10_dev_coverage_denominator_and_strict_checkpoint_selection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expected_ids = [f"dev__{i:02d}" for i in range(1, 21)]
    episodes: list[EpisodeRecord] = []
    # 5 resolved + 5 graded-unresolved = 10 valid graded
    for idx in range(1, 11):
        resolved = idx <= 5
        patch_i = PatchArtifact(
            instance_id=f"dev__{idx:02d}",
            base_commit="abc",
            patch_text="diff --git a/x.py b/x.py\n+1\n",
            patch_sha256="h",
            is_empty=False,
            apply_verified=True,
        )
        episodes.append(
            EpisodeRecord(
                instance_id=f"dev__{idx:02d}",
                run_id="r",
                episode_id=f"e-{idx}",
                root_session_id=f"e-{idx}-main",
                experiment_group=ExperimentGroup.B3,
                policy_version="b3-dev",
                base_commit="abc",
                ended_by=ErrorCode.EARLY_STOPPED if resolved else ErrorCode.MAX_TURNS_REACHED,
                patch=patch_i,
                grade=GraderResult(
                    instance_id=f"dev__{idx:02d}",
                    base_commit="abc",
                    patch_sha256="h",
                    status="GRADED",
                    f2p_passed=1 if resolved else 0,
                    f2p_total=1,
                    p2p_passed=1,
                    p2p_total=1,
                    resolved=resolved,
                ),
                prompt_tokens=100,
                completion_tokens=50,
            )
        )
    # 5 INFRA_ERROR episodes + 5 missing (unrun) = 10 ungraded
    for idx in range(11, 16):
        patch_i = PatchArtifact(
            instance_id=f"dev__{idx:02d}",
            base_commit="abc",
            patch_text="diff --git a/x.py b/x.py\n+1\n",
            patch_sha256="h",
            is_empty=False,
            apply_verified=True,
        )
        episodes.append(
            EpisodeRecord(
                instance_id=f"dev__{idx:02d}",
                run_id="r",
                episode_id=f"e-{idx}",
                root_session_id=f"e-{idx}-main",
                experiment_group=ExperimentGroup.B3,
                policy_version="b3-dev",
                base_commit="abc",
                ended_by=ErrorCode.INFRA_ERROR,
                patch=patch_i,
                grade=GraderResult(
                    instance_id=f"dev__{idx:02d}",
                    base_commit="abc",
                    patch_sha256="h",
                    status="INFRA_ERROR",
                    error_detail="docker timeout",
                ),
            )
        )

    summary = cli.summarize_episodes(episodes, expected_task_ids=expected_ids)
    assert summary["total_tasks"] == 20
    assert summary["graded_count"] == 10
    assert summary["valid_grade_coverage"] == pytest.approx(0.5)
    assert summary["resolved_count"] == 5
    assert summary["resolved_rate_over_total"] == pytest.approx(5 / 20)
    assert summary["resolved_rate_over_graded"] == pytest.approx(5 / 10)
    assert len(summary["ungraded_tasks"]) == 10  # type: ignore[arg-type]

    retry_log = tmp_path / "episodes.jsonl"
    failure = episodes[0].model_copy(update={"ended_by": ErrorCode.INFRA_ERROR, "grade": None})
    retry_log.write_text(f"{failure.model_dump_json()}\n{episodes[0].model_dump_json()}\n")
    assert cli.main(["summarize", "--episodes", str(retry_log)]) == 0
    retry_summary = json.loads(capsys.readouterr().out)
    assert retry_summary["resolved_count"] == retry_summary["total_tasks"] == 1
    assert retry_summary["valid_grade_coverage"] == 1.0

    # Strict parser rejects incomplete coverage and names pending tasks
    task_hash = hashlib.sha256(json.dumps(expected_ids).encode()).hexdigest()
    partial_report = {
        "sealed": False,
        "experiment_group": "b3",
        "run_identity": {
            "experiment_group": "b3",
            "task_ids_sha256": task_hash,
            "task_split": "dev",
        },
        "summary": summary,
    }
    with pytest.raises(ValueError, match="task_split=dev"):
        parse_dev_checkpoint_metrics(
            {
                **partial_report,
                "run_identity": {**partial_report["run_identity"], "task_split": "train"},
            },
            expected_group=ExperimentGroup.B3,
            expected_task_ids_sha256=task_hash,
            expected_total_tasks=20,
        )
    with pytest.raises(ValueError, match="incomplete valid-grade coverage") as exc:
        parse_dev_checkpoint_metrics(
            partial_report,
            expected_group=ExperimentGroup.B3,
            expected_task_ids_sha256=task_hash,
            expected_total_tasks=20,
        )
    assert "dev__11" in str(exc.value) and "dev__20" in str(exc.value)

    # Strict parser rejects wrong group, missing fields, and mismatched task hash
    with pytest.raises(ValueError, match="experiment_group mismatch"):
        parse_dev_checkpoint_metrics(
            {**partial_report, "experiment_group": "b2"},
            expected_group=ExperimentGroup.B3,
            expected_task_ids_sha256=task_hash,
            expected_total_tasks=20,
        )
    with pytest.raises(ValueError, match="task_ids_sha256 mismatch"):
        parse_dev_checkpoint_metrics(
            partial_report,
            expected_group=ExperimentGroup.B3,
            expected_task_ids_sha256="other_hash",
            expected_total_tasks=20,
        )
    with pytest.raises(ValueError, match="missing required field"):
        parse_dev_checkpoint_metrics(
            {**partial_report, "summary": {"resolved_count": 5}},
            expected_group=ExperimentGroup.B3,
            expected_task_ids_sha256=task_hash,
            expected_total_tasks=20,
        )

    # select_best_checkpoint blocks automatic selection on incomplete candidate or task mismatch
    b3_full = CheckpointMetrics(
        "b3",
        resolved_count=5,
        mean_f2p=0.3,
        mean_total_tokens=1000.0,
        experiment_group="b3",
        task_ids_sha256=task_hash,
        total_tasks=20,
        graded_count=20,
    )
    cand_partial = CheckpointMetrics(
        "b4-u0020",
        resolved_count=9,
        mean_f2p=0.6,
        mean_total_tokens=900.0,
        updates_completed=20,
        experiment_group="b4",
        task_ids_sha256=task_hash,
        total_tasks=20,
        graded_count=19,
        ungraded_instance_ids=("dev__19",),
    )
    sel_inc = select_best_checkpoint(b3_full, [cand_partial])
    assert sel_inc.status == "incomplete_coverage"
    assert sel_inc.best_candidate is None
    assert sel_inc.pending_regrade_ids == ("dev__19",)

    cand_wrong_set = CheckpointMetrics(
        "b4-u0020",
        resolved_count=9,
        mean_f2p=0.6,
        mean_total_tokens=900.0,
        updates_completed=20,
        experiment_group="b4",
        task_ids_sha256="different_hash",
        total_tasks=20,
        graded_count=20,
    )
    sel_mismatch = select_best_checkpoint(b3_full, [cand_wrong_set])
    assert sel_mismatch.status == "task_set_mismatch" and sel_mismatch.best_candidate is None


def test_p1_10_wave4_cli_rejects_substituted_dev_list(tmp_path: Path) -> None:
    import runpy

    task = _make_task("custom__1", "abc", None, split="dev")
    tasks = tmp_path / "one.jsonl"
    tasks.write_text(task.model_dump_json() + "\n")
    root = Path(__file__).resolve().parents[1]
    main = runpy.run_path(str(root / "scripts" / "run_wave4_grpo.py"))["main"]
    with pytest.raises(SystemExit, match="complete Dev split"):
        main(
            [
                "--config",
                str(root / "configs" / "training.toml"),
                "--manifest",
                str(root / "manifests" / "stage0_manifest.json"),
                "--train-tasks",
                str(tasks),
                "--dev-tasks",
                str(tasks),
                "--b3-merged",
                str(tmp_path),
                "--b3-dev-summary",
                str(tmp_path / "unused"),
            ]
        )


# ---------------------------------------------------------------------------
# P1-11: BF16 behavior logprobs (<= 1e-3) + strict counterexamples
# ---------------------------------------------------------------------------
def test_p1_11_bf16_aligned_sampling_and_counterexample_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _save_tiny_qwen3(tmp_path / "bf16_qwen3", hidden_size=64, num_layers=3)
    settings = TrainingSettings(model=ModelSettings(dtype="bfloat16", rank=4, alpha=8))
    peft_model, tok, _ = model_setup.prepare_sft_training(settings, model_dir, device="cpu")
    assert peft_model.get_input_embeddings().weight.dtype == torch.bfloat16

    # Give LoRA B non-zero initial weights so adapter perturbation tests are sensitive
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)

    client = LocalQwen.from_loaded(peft_model, tok, name="bf16-test")

    draws: list[float] = []
    multinomial = torch.multinomial

    def capture_draw(probs, *args, **kwargs):
        sampled_id = multinomial(probs, *args, **kwargs)
        draws.append(float(probs[sampled_id.item()].log()))
        return sampled_id

    monkeypatch.setattr(torch, "multinomial", capture_draw)
    # Positive checks across 3 random seeds (both LocalQwen.sample_for_grpo and sample_main_turn)
    for seed in (11, 29, 53):
        draws.clear()
        gen1 = torch.Generator(device="cpu").manual_seed(seed)
        sampled = client.sample_for_grpo(
            "system", "user bug fix", turn=1, max_tokens=12, temperature=1.0, generator=gen1
        )
        turn = sampled.generation
        assert turn.generation_params["old_logprob_source"] == "sampling_step"
        assert turn.old_logprobs == pytest.approx(draws, rel=0, abs=1e-6)
        with torch.no_grad():
            recomputed = main_logprobs(peft_model.eval(), turn)
        old = recomputed.new_tensor(turn.old_logprobs)
        assert float((recomputed - old).abs().max().item()) <= 1e-3

        draws.clear()
        gen2 = torch.Generator(device="cpu").manual_seed(seed + 100)
        turn2 = sample_main_turn(
            peft_model,
            turn.input_ids,
            turn=1,
            max_tokens=40,
            temperature=1.0,
            generator=gen2,
            stop_ids=set(),
        )
        with torch.no_grad():
            recomputed2 = main_logprobs(peft_model.eval(), turn2)
        assert len(turn2.generated_ids) == 40
        assert turn2.old_logprobs == pytest.approx(draws, rel=0, abs=1e-6)
        old2 = recomputed2.new_tensor(turn2.old_logprobs)
        assert float((recomputed2 - old2).abs().max().item()) <= 1e-3

    # Training uses the same causal distribution, with one differentiable replay per turn.
    active = main_logprobs(peft_model.eval(), turn2)
    torch.testing.assert_close(active.detach(), old2, atol=1e-3, rtol=0)
    active.mean().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in peft_model.parameters()
        if p.requires_grad
    )
    peft_model.zero_grad(set_to_none=True)

    # Counterexample 1: Perturb prefix -> exceeds 1e-3
    bad_prefix = turn.model_copy(update={"input_ids": (12, 13, 15, 14)})
    with torch.no_grad():
        err_prefix = float((main_logprobs(peft_model.eval(), bad_prefix) - old).abs().max().item())
    assert err_prefix > 1e-3

    # Counterexample 2: Perturb temperature -> exceeds 1e-3
    bad_temp = turn.model_copy(
        update={"generation_params": {**turn.generation_params, "temperature": 0.5}}
    )
    with torch.no_grad():
        err_temp = float((main_logprobs(peft_model.eval(), bad_temp) - old).abs().max().item())
    assert err_temp > 1e-3

    # Counterexample 3: Perturb non-zero LoRA weight -> exceeds 1e-3
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.add_(0.5)
        err_weight = float((main_logprobs(peft_model.eval(), turn) - old).abs().max().item())
    assert err_weight > 1e-3


# ---------------------------------------------------------------------------
# P1-12: GRPO crash after latest.pt recovers metrics & pending due Dev eval
# ---------------------------------------------------------------------------
def test_p1_12_grpo_crash_after_checkpoint_recovers_metrics_and_due_dev_eval(
    tmp_path: Path,
) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    b3_merged = _save_tiny_qwen3(tmp_path / "b3_merged", hidden_size=16, num_layers=1)
    train_tasks = [
        _make_task("tr__1", base_sha, ref_patch, split="train"),
        _make_task("tr__2", base_sha, ref_patch, split="train"),
    ]
    dev_tasks = [_make_task("dv__1", base_sha, ref_patch, split="dev")]
    ws_factory = _local_ws_factory(tmp_path / "ws_grpo", src_repo)
    settings = TrainingSettings(
        model=ModelSettings(dtype="float32", rank=2, alpha=4),
        grpo=GRPOSettings(
            learning_rate=1e-4,
            completion_budget=64,
            kl_beta=0.04,
            dev_eval_every_updates=1,
        ),
        harness=HarnessSettings(max_turns=1, main_max_tokens=6, sub_max_tokens=256),
    )

    counter = {"n": 0}

    def _varying_grader(patch: PatchArtifact) -> GraderResult:
        counter["n"] += 1
        passed = 1 if (counter["n"] % 2 == 0) else 0
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="GRADED",
            f2p_passed=passed,
            f2p_total=1,
            p2p_passed=1,
            p2p_total=1,
            resolved=(passed == 1),
        )

    b3_dev = CheckpointMetrics(
        checkpoint_id="b3",
        resolved_count=0,
        mean_f2p=0.0,
        mean_total_tokens=99999.0,
        experiment_group="b3",
        task_ids_sha256=task_list_sha256(dev_tasks),
        total_tasks=len(dev_tasks),
        graded_count=len(dev_tasks),
    )
    grpo_out = tmp_path / "grpo_crash_recovery"

    # Inject crash immediately after latest.pt is saved on update 1 (BEFORE metrics & Dev eval!)
    def _crash_after_ckpt1(updates: int, group_idx: int) -> None:
        if updates == 1 and group_idx == 0:
            raise RuntimeError("simulated power loss after latest.pt")

    with pytest.raises(RuntimeError, match="simulated power loss after latest.pt"):
        run_grpo_pipeline(
            train_tasks,
            dev_tasks,
            b3_merged_path=b3_merged,
            b3_dev_metrics=b3_dev,
            settings=settings,
            workspace_factory=ws_factory,
            sub_model=_SimpleFixSub(),
            grade=_varying_grader,
            output_dir=grpo_out,
            epochs=1.0,
            max_groups=2,
            device="cpu",
            resume=True,
            on_after_checkpoint=_crash_after_ckpt1,
        )

    assert (grpo_out / "checkpoints" / "latest.pt").exists()
    assert not (grpo_out / "grpo_metrics.jsonl").exists()
    assert not (grpo_out / "dev_checkpoints.jsonl").exists()

    # Rollout data can reach disk before the next training checkpoint, even mid-record.
    traj_file = grpo_out / "grpo_trajectories.jsonl"
    committed = traj_file.read_bytes()
    with traj_file.open("ab") as handle:
        handle.write(committed + b'{"group_id":')

    # Resume cleanly: must flush group 0 metric row, run pending b4-u0001 Dev eval, then group 1!
    report = run_grpo_pipeline(
        train_tasks,
        dev_tasks,
        b3_merged_path=b3_merged,
        b3_dev_metrics=b3_dev,
        settings=settings,
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_varying_grader,
        output_dir=grpo_out,
        epochs=1.0,
        max_groups=2,
        device="cpu",
        resume=True,
    )
    assert report["updates_completed"] == 2
    assert report["counters"]["sampled_groups"] == 2  # type: ignore[index]
    rows = [json.loads(line) for line in traj_file.read_bytes().splitlines()]
    assert len(rows) == len({r["episode_id"] for r in rows}) == 8
    assert traj_file.read_bytes().startswith(committed)
    metrics_rows = [
        json.loads(line)
        for line in (grpo_out / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["group_index"] for row in metrics_rows] == [0, 1]

    dev_rows = [
        json.loads(line)
        for line in (grpo_out / "dev_checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["updates_completed"] for row in dev_rows] == [1, 2]
    assert (grpo_out / "checkpoints" / "b4-u0001" / "adapter_config.json").exists()
    assert (grpo_out / "checkpoints" / "b4-u0002" / "adapter_config.json").exists()
    assert report["selection_status"] in ("selected_b4", "keep_b3")


# ---------------------------------------------------------------------------
# P2-13: Persist GRPO trajectories + Main sampling events & independent disk verify
# ---------------------------------------------------------------------------
def test_p2_13_grpo_trajectory_disk_persistence_and_independent_recomputation(
    tmp_path: Path,
) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    model_dir = _save_tiny_qwen3(tmp_path / "tiny_p213", hidden_size=16, num_layers=1)
    task = _make_task("p213__1", base_sha, ref_patch)
    ws_factory = _local_ws_factory(tmp_path / "ws_p213", src_repo)
    settings = TrainingSettings(
        model=ModelSettings(dtype="float32", rank=2, alpha=4),
        harness=HarnessSettings(max_turns=1, main_max_tokens=6, sub_max_tokens=256),
    )
    model, tok, _ = model_setup.prepare_grpo_from_b3(settings, model_dir, device="cpu")
    client = LocalQwen.from_loaded(model, tok, name="b4-u0000-g0000")
    gen = torch.Generator(device="cpu").manual_seed(99)

    from copatch_rl.pipelines import HarnessEpisodeRunner

    cfg = RunConfig(
        experiment_group=ExperimentGroup.B4, mode="hybrid", policy_version="b4-u0000-g0000", seed=7
    )
    adapter = TrainingAdapter(
        lambda t, c, ep_id: HarnessEpisodeRunner(
            workspace_factory=ws_factory,
            sub_model=_SimpleFixSub(),
            main_model=client,
            run_id="r-p213",
            harness=settings.harness,
            grpo_temperature=1.0,
            grpo_generator=gen,
        ),
        _calc_grader,
    )
    group = adapter.sample_group(task, cfg, group_size=4, group_id="g-disk")
    assert isinstance(group, RolloutGroup) and group.complete

    # Verify private events.jsonl recorded main_generation with token IDs & old_logprobs
    first_ep_id = group.trajectories[0].episode.episode_id
    events_file = tmp_path / "ws_p213" / first_ep_id / "events.jsonl"
    events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
    main_gen_events = [ev for ev in events if ev["kind"] == "main_generation"]
    assert len(main_gen_events) >= 1
    assert main_gen_events[0]["group_id"] == "g-disk"
    assert main_gen_events[0]["policy_version"] == "b4-u0000-g0000"
    assert len(main_gen_events[0]["generated_ids"]) == len(main_gen_events[0]["old_logprobs"])

    # Persist group trajectories to disk, release in-memory objects, and verify independently
    traj_file = tmp_path / "grpo_trajectories.jsonl"
    assert persist_group_trajectories(traj_file, group, group_index=0) == 4
    del group

    verify = verify_persisted_trajectories(traj_file, model, tolerance=1e-3, group_id="g-disk")
    assert verify["passed"] is True
    assert verify["trajectories_checked"] == 4
    assert verify["turns_checked"] >= 4
    assert float(verify["max_abs_err"]) <= 1e-3  # type: ignore[arg-type]
    with traj_file.open("ab") as handle:
        handle.write(traj_file.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Duplicate episode"):
        verify_persisted_trajectories(traj_file, model, tolerance=1e-3, group_id="g-disk")


# ---------------------------------------------------------------------------
# P2-14: Reclaim settled workspace trees while preserving patch replay & fault trees
# ---------------------------------------------------------------------------
def test_p2_14_workspace_reclamation_preserves_patch_replay_and_fault_workspaces(
    tmp_path: Path,
) -> None:
    src_repo = tmp_path / "src"
    base_sha, ref_patch = _make_git_repo(src_repo)
    # Add a large tracked payload file so repo reclamation saves significant measurable bytes
    (src_repo / "large_asset.txt").write_text("X" * 200_000, encoding="utf-8")
    _git(src_repo, "checkout", base_sha)
    _git(src_repo, "add", "large_asset.txt")
    _git(src_repo, "commit", "-m", "add large asset")
    base_with_asset = _git(src_repo, "rev-parse", "HEAD")

    tasks = [
        _make_task("settled__1", base_with_asset, ref_patch, split="dev"),
        _make_task("faulted__2", base_with_asset, ref_patch, split="dev"),
    ]
    ws_root = tmp_path / "ws_disk"
    ws_factory = _local_ws_factory(ws_root, src_repo)

    def _mixed_grader(patch: PatchArtifact) -> GraderResult:
        if patch.instance_id == "faulted__2":
            return GraderResult(
                instance_id=patch.instance_id,
                base_commit=patch.base_commit,
                patch_sha256=patch.patch_sha256,
                status="INFRA_ERROR",
                error_detail="simulated container failure",
            )
        return _calc_grader(patch)

    report = run_batch_evaluation(
        tasks,
        config=RunConfig(experiment_group=ExperimentGroup.B0, mode="local", policy_version="disk"),
        workspace_factory=ws_factory,
        sub_model=_SimpleFixSub(),
        grade=_mixed_grader,
        output_dir=tmp_path / "eval_disk",
        run_id="disk",
        reclaim_workspaces=True,
    )
    disk_stats = report["workspace_disk_stats"]
    assert isinstance(disk_stats, dict)
    assert disk_stats["settled_reclaimed_count"] == 1
    assert disk_stats["fault_preserved_count"] == 1
    assert disk_stats["reclaimed_bytes"] >= 350_000

    # Settled workspace reclaimed repo/base_repo, preserved events + episode.json + candidate.patch
    settled_dir = ws_root / "disk-001"
    assert not (settled_dir / "repo").exists()
    assert not (settled_dir / "base_repo").exists()
    assert (settled_dir / "events.jsonl").exists()
    assert (settled_dir / "episode.json").exists()
    assert (settled_dir / "candidate.patch").exists()
    assert dir_size_bytes(settled_dir) < 50_000

    # Replay preserved candidate.patch onto a clean base_commit copy and verify exact file SHA-256
    ep_settled = EpisodeRecord.model_validate_json(
        (settled_dir / "episode.json").read_text(encoding="utf-8")
    )
    assert ep_settled.patch is not None and ep_settled.patch.apply_verified
    clean_replay = tmp_path / "clean_replay"
    shutil.copytree(src_repo, clean_replay)
    _git(clean_replay, "checkout", "--force", base_with_asset)
    patch_bytes = (settled_dir / "candidate.patch").read_bytes()
    applied = subprocess.run(
        ["git", "apply", "-"], cwd=clean_replay, input=patch_bytes, capture_output=True, check=False
    )
    assert applied.returncode == 0, applied.stderr.decode()
    replayed_sha = hashlib.sha256((clean_replay / "calc.py").read_bytes()).hexdigest()
    assert replayed_sha == ep_settled.patch.file_sha256["calc.py"]

    # Faulted workspace preserved repo/base_repo for post-mortem inspection
    faulted_dir = ws_root / "disk-002"
    assert (faulted_dir / "repo").exists()
    assert (faulted_dir / "base_repo").exists()
