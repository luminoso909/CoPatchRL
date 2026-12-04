"""Offline Mock tests for Stage 2 preflight, SWE container grader, and Waves 1-5 cloud pipelines."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from copatch_rl.contracts import (
    Difficulty,
    ExperimentGroup,
    GraderResult,
    PatchArtifact,
    RunConfig,
    SFTSample,
    TaskSpec,
)
from copatch_rl.execution.grader import (
    END_TEST_OUTPUT,
    START_TEST_OUTPUT,
    GraderExtra,
    grade_patch_in_container,
    make_container_grader,
    parse_eval_log,
)
from copatch_rl.execution.project import CheckResult, RepoWorkspace, run_local_command
from copatch_rl.models.project import LocalQwen, Reply
from copatch_rl.pipelines import (
    load_sft_samples_jsonl,
    run_batch_evaluation,
    run_grpo_pipeline,
    run_sft_pipeline,
    run_stage2_preflight,
    task_list_sha256,
)
from copatch_rl.training.config import (
    GRPOSettings,
    HarnessSettings,
    ModelSettings,
    SFTSettings,
    TrainingSettings,
)
from copatch_rl.training.sft import filter_sft_samples

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers_lib = pytest.importorskip("tokenizers")
pytest.importorskip("peft")

from copatch_rl.training.grpo_adapter import CheckpointMetrics  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _make_git_repo_with_future_leak(repo_dir: Path) -> tuple[str, str]:
    """Create a real git repo with base bug commit + future fix branch (to test sanitation)."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo_dir / "test_calc.py").write_text(
        "from calc import add\ndef test_ok():\n    assert add(2, 0) == 2\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "base buggy commit")
    base_sha = _git(repo_dir, "rev-parse", "HEAD")

    # Add a future fix commit on a separate branch that sanitation MUST purge.
    _git(repo_dir, "checkout", "-b", "future-fix")
    (repo_dir / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _git(repo_dir, "add", "calc.py")
    _git(repo_dir, "commit", "-m", "future gold fix")
    ref_patch = _git(repo_dir, "diff", base_sha, "HEAD") + "\n"
    _git(repo_dir, "checkout", base_sha)
    return base_sha, ref_patch


def _save_tiny_qwen3_checkpoint(model_dir: Path) -> Path:
    """Save a real tiny Qwen3 causal LM + WordLevel tokenizer with chat template on disk."""
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "diagnosis:": 4,
        "simple": 5,
        "fix": 6,
        "```yaml": 7,
        "steps:": 8,
        "searcher": 9,
        "coder": 10,
        "tester": 11,
        "```": 12,
        "system": 13,
        "user": 14,
        "assistant": 15,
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

    torch.manual_seed(123)
    model = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    model.save_pretrained(model_dir, safe_serialization=True)
    return model_dir


class _MockSubModel:
    name = "mock-qwen3-8b"

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        if "searcher" in system:
            text = json.dumps({"tool": "finish", "report": "Found bug in calc.py add()"})
        elif "planner" in system:
            text = json.dumps({"tool": "finish", "report": "Change a - b to a + b in calc.py"})
        elif "reviewer" in system:
            text = json.dumps({"tool": "finish", "report": "Looks safe and minimal"})
        elif "coder" in system:
            if "Tool result:" in user:
                text = json.dumps({"tool": "finish", "report": "Patched calc.py"})
            else:
                text = json.dumps(
                    {
                        "tool": "Edit",
                        "path": "calc.py",
                        "old_string": "return a - b",
                        "new_string": "return a + b",
                    }
                )
        else:
            text = json.dumps(
                {
                    "tool": "finish",
                    "repro_script": "from calc import add\nassert add(2, 3) == 5\n",
                    "regression_cmd": [sys.executable, "-m", "pytest", "-q", "test_calc.py"],
                    "report": "Repro and regression ready",
                }
            )
        return Reply(text, self.name, 20, 15)

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        return [self.reply(s, u, max_tokens) for s, u in prompts]


class _MockTeacherMain:
    name = "mock-teacher-main"

    def __init__(self) -> None:
        self.calls = 0

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        self.calls += 1
        dag = (
            "diagnosis: Single-file bug in add(), route S->C->T.\n"
            "```yaml\n"
            "steps:\n"
            "  - step: 1\n"
            "    agents:\n"
            "      - agent: searcher\n"
            "        ref: []\n"
            "  - step: 2\n"
            "    agents:\n"
            "      - agent: coder\n"
            "        ref: [searcher]\n"
            "  - step: 3\n"
            "    agents:\n"
            "      - agent: tester\n"
            "        ref: [coder]\n"
            "```"
        )
        return Reply(dag, self.name, 30, 40)

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        return [self.reply(s, u, max_tokens) for s, u in prompts]


def _make_task(
    instance_id: str,
    base_commit: str,
    ref_patch: str,
    *,
    split: str = "train",
    difficulty: Difficulty = Difficulty.EASY,
) -> TaskSpec:
    return TaskSpec(
        instance_id=instance_id,
        repo="demo/calc",
        base_commit=base_commit,
        problem_statement="add(2, 3) returns -1 instead of 5.",
        split=split,  # type: ignore[arg-type]
        source="swe_gym_lite" if split != "heldout" else "swe_bench_verified",
        image_tag=f"mock/{instance_id.lower()}:latest",
        difficulty=difficulty,
        difficulty_basis="human_time" if split == "heldout" else "patch_size",
        reference_patch=ref_patch,
        fail_to_pass=("test_calc.py::test_add_bug",),
        pass_to_pass=("test_calc.py::test_ok",),
    )


def _mock_grader_for_calc(patch: PatchArtifact) -> GraderResult:
    if not patch.apply_verified:
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=patch.image_tag,
            status="DELIVERY_FAULT",
            error_detail="not verified",
        )
    if patch.is_empty:
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=patch.image_tag,
            status="EMPTY_PATCH",
        )
    fixed = "return a + b" in patch.patch_text
    return GraderResult(
        instance_id=patch.instance_id,
        base_commit=patch.base_commit,
        patch_sha256=patch.patch_sha256,
        image_tag=patch.image_tag,
        status="GRADED",
        f2p_passed=1 if fixed else 0,
        f2p_total=1,
        p2p_passed=1,
        p2p_total=1,
        no_regression_tests=False,
        resolved=fixed,
    )


def test_grader_parsers_and_fault_isolation() -> None:
    pytest_out = (
        f"{START_TEST_OUTPUT}\n"
        "PASSED tests/test_a.py::test_fix\n"
        "FAILED tests/test_a.py::test_other - AssertionError\n"
        "PASSED tests/test_a.py::test_reg\n"
        f"{END_TEST_OUTPUT}\n"
    )
    parsed_py = parse_eval_log(pytest_out)
    assert parsed_py["tests/test_a.py::test_fix"] == "PASSED"
    assert parsed_py["tests/test_a.py::test_other"] == "FAILED"

    django_out = (
        f"{START_TEST_OUTPUT}\n"
        "test_count (agg.tests.AggCase) ... ok\n"
        "test_doc (agg.tests.AggCase) ... FAIL\n"
        "test_skip (agg.tests.AggCase) ... skipped 'not applicable'\n"
        f"{END_TEST_OUTPUT}\n"
    )
    parsed_dj = parse_eval_log(django_out, log_parser="parse_log_django")
    assert parsed_dj["test_count (agg.tests.AggCase)"] == "PASSED"
    assert parsed_dj["test_doc (agg.tests.AggCase)"] == "FAILED"
    assert parsed_dj["test_skip (agg.tests.AggCase)"] == "SKIPPED"

    sympy_out = f"{START_TEST_OUTPUT}\ntest_Function ok\ntest_Integer F\n{END_TEST_OUTPUT}\n"
    parsed_sy = parse_eval_log(sympy_out, log_parser="parse_log_sympy")
    assert parsed_sy == {"test_Function": "PASSED", "test_Integer": "FAILED"}

    task = TaskSpec(
        instance_id="moto__1",
        repo="getmoto/moto",
        base_commit="abc123",
        problem_statement="bug",
        split="train",
        source="swe_gym_lite",
        image_tag="xingyaoww/sweb.eval.x86_64.moto_s_1:latest",
        difficulty=Difficulty.EASY,
        difficulty_basis="patch_size",
        fail_to_pass=("tests/test_a.py::test_fix", "tests/test_a.py::test_other"),
        pass_to_pass=(),
    )
    valid_patch = PatchArtifact(
        instance_id="moto__1",
        base_commit="abc123",
        patch_text="diff --git a/x.py b/x.py\n+1\n",
        patch_sha256="deadbeef",
        is_empty=False,
        apply_verified=True,
    )
    # Partial fix with empty p2p -> no_regression_tests=True, resolved=False.
    res = grade_patch_in_container(
        task,
        valid_patch,
        extra=GraderExtra(instance_id="moto__1", test_patch="diff --git a/t.py b/t.py\n"),
        runner=lambda img, edir, t: CheckResult(1, pytest_out),
    )
    assert res.status == "GRADED"
    assert res.f2p_passed == 1 and res.f2p_total == 2
    assert res.p2p_total == 0 and res.no_regression_tests is True and res.resolved is False

    # Empty patch must not invoke container runner.
    called = False

    def _fail_if_called(img: str, edir: Path, t: int) -> CheckResult:
        nonlocal called
        called = True
        return CheckResult(0, "")

    empty_patch = PatchArtifact(
        instance_id="moto__1",
        base_commit="abc123",
        patch_text="",
        patch_sha256="emptyhash",
        is_empty=True,
        apply_verified=True,
    )
    res_empty = grade_patch_in_container(task, empty_patch, runner=_fail_if_called)
    assert res_empty.status == "EMPTY_PATCH" and res_empty.no_regression_tests is True
    assert not called

    # Unverified patch -> DELIVERY_FAULT.
    bad_patch = valid_patch.model_copy(update={"apply_verified": False})
    assert grade_patch_in_container(task, bad_patch, runner=_fail_if_called).status == (
        "DELIVERY_FAULT"
    )

    # Candidate apply failure inside container -> DELIVERY_FAULT.
    res_apply = grade_patch_in_container(
        task,
        valid_patch,
        runner=lambda img, edir, t: CheckResult(10, "COPATCH_STAGE_ERROR=CANDIDATE_APPLY_FAILED"),
    )
    assert res_apply.status == "DELIVERY_FAULT"

    # Container crash before START_TEST_OUTPUT -> INFRA_ERROR.
    res_crash = grade_patch_in_container(
        task,
        valid_patch,
        runner=lambda img, edir, t: CheckResult(125, "docker: Error response: no such image"),
    )
    assert res_crash.status == "INFRA_ERROR"

    # A module-level collection error is not evidence that either expected test ran.
    for rc, lines in (
        (2, "ERROR tests/test_a.py"),
        (1, "FAILED tests/test_unrelated.py::test_other"),
        (2, "PASSED tests/test_a.py::test_fix\nERROR tests/test_b.py"),
    ):
        log = f"{START_TEST_OUTPUT}\n{lines}\n{END_TEST_OUTPUT}\n"
        missing = grade_patch_in_container(
            task, valid_patch, runner=lambda *_, rc=rc, log=log: CheckResult(rc, log)
        )
        assert missing.status == "INFRA_ERROR" and missing.f2p_passed is None

    failed = f"{START_TEST_OUTPUT}\nFAILED tests/test_a.py::test_fix\n{END_TEST_OUTPUT}\n"
    zero = grade_patch_in_container(task, valid_patch, runner=lambda *_: CheckResult(1, failed))
    assert zero.status == "GRADED" and zero.f2p_passed == 0

    # make_container_grader returns INFRA_ERROR for unknown task ID.
    grader_cb = make_container_grader({task.instance_id: task}, {})
    unknown = valid_patch.model_copy(update={"instance_id": "missing__999"})
    assert grader_cb(unknown).status == "INFRA_ERROR"


def test_cloud_preflight_gpu_validation_and_vllm_commands() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "cloud_preflight.py"
    spec = importlib.util.spec_from_file_location("cloud_preflight", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cloud_preflight"] = mod
    spec.loader.exec_module(mod)

    v100 = mod.parse_nvidia_smi_csv("Tesla V100-SXM2-32GB, 32768, 7.0\n")
    assert len(v100) == 1 and v100[0].vllm_compatible is False

    rtx4090 = mod.parse_nvidia_smi_csv("NVIDIA GeForce RTX 4090, 32768, 8.9\n")
    assert len(rtx4090) == 1
    assert rtx4090[0].vllm_compatible is True
    assert rtx4090[0].memory_total_mib == 32768

    cmd_w1 = mod.build_vllm_command(
        model_path_or_id="/models/Qwen3-8B-AWQ",
        served_model_name="Qwen/Qwen3-8B-AWQ",
        wave="wave1",
    )
    assert "--gpu-memory-utilization" in cmd_w1
    assert cmd_w1[cmd_w1.index("--gpu-memory-utilization") + 1] == "0.85"
    assert "awq_marlin" in cmd_w1

    cmd_w4 = mod.build_vllm_command(
        model_path_or_id="/models/Qwen3-8B-AWQ",
        served_model_name="Qwen/Qwen3-8B-AWQ",
        wave="wave4",
    )
    assert cmd_w4[cmd_w4.index("--gpu-memory-utilization") + 1] == "0.45"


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


def test_batch_evaluation_resume_sealing_and_teacher_sft_extraction(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo"
    base_sha, ref_patch = _make_git_repo_with_future_leak(src_repo)
    tasks = [
        _make_task("demo__1", base_sha, ref_patch, split="train"),
        _make_task("demo__2", base_sha, ref_patch, split="train"),
    ]

    ws_factory = _local_ws_factory(tmp_path / "ws", src_repo)
    teacher = _MockTeacherMain()
    sft_out = tmp_path / "real_sft.jsonl"
    out_dir = tmp_path / "eval_out"
    cfg = RunConfig(
        experiment_group=ExperimentGroup.B3,
        mode="local",
        policy_version="wave1-teacher",
        seed=42,
    )

    rep1 = run_batch_evaluation(
        tasks,
        config=cfg,
        workspace_factory=ws_factory,
        sub_model=_MockSubModel(),
        main_model=teacher,
        grade=_mock_grader_for_calc,
        output_dir=out_dir,
        extract_sft_path=sft_out,
    )
    assert rep1["completed"] == 2
    assert rep1["summary"]["resolved_count"] == 2  # type: ignore[index]
    assert teacher.calls == 2

    # Extracted real_run SFTSamples must pass the 5-stage SFT quality sieve.
    extracted = load_sft_samples_jsonl(sft_out)
    assert len(extracted) == 2
    sieve = filter_sft_samples(extracted)
    assert sieve.real_run_count == 2 and sieve.synthetic_count == 0

    # Resume must skip all already-completed tasks (0 new Main calls).
    calls_before = teacher.calls
    rep2 = run_batch_evaluation(
        tasks,
        config=cfg,
        workspace_factory=ws_factory,
        sub_model=_MockSubModel(),
        main_model=teacher,
        grade=_mock_grader_for_calc,
        output_dir=out_dir,
        resume=True,
    )
    assert teacher.calls == calls_before and rep2["completed"] == 2

    # Sealed Held-out mode must suppress metrics and only report completion counts.
    heldout_tasks = [_make_task("ver__1", base_sha, ref_patch, split="heldout")]
    sealed_dir = tmp_path / "sealed"
    sealed_rep = run_batch_evaluation(
        heldout_tasks,
        config=RunConfig(
            experiment_group=ExperimentGroup.B0,
            mode="local",
            policy_version="b0-sealed",
            seed=42,
        ),
        workspace_factory=ws_factory,
        sub_model=_MockSubModel(),
        grade=_mock_grader_for_calc,
        output_dir=sealed_dir,
        seal_results=True,
    )
    assert sealed_rep["sealed"] is True
    assert "summary" not in sealed_rep
    assert (sealed_dir / "sealed_status.json").exists()
    assert not (sealed_dir / "summary.json").exists()


def test_stage2_preflight_all_three_items_end_to_end(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo"
    base_sha, ref_patch = _make_git_repo_with_future_leak(src_repo)
    model_dir = _save_tiny_qwen3_checkpoint(tmp_path / "tiny_qwen3")

    difficulties = (
        Difficulty.EASY,
        Difficulty.EASY,
        Difficulty.MEDIUM,
        Difficulty.MEDIUM,
        Difficulty.HARD,
        Difficulty.HARD,
    )
    smoke_tasks = [
        _make_task(f"smoke__{i}", base_sha, ref_patch, split="train", difficulty=diff)
        for i, diff in enumerate(difficulties, 1)
    ]
    ws_factory = _local_ws_factory(tmp_path / "ws_s2", src_repo)

    settings = TrainingSettings(
        model=ModelSettings(dtype="float32", rank=2, alpha=4),
        sft=SFTSettings(epochs=1),
        grpo=GRPOSettings(completion_budget=64, dev_eval_every_updates=1),
        harness=HarnessSettings(max_turns=1, main_max_tokens=8, sub_max_tokens=256),
    )

    report = run_stage2_preflight(
        smoke_tasks,
        workspace_factory=ws_factory,
        sub_model=_MockSubModel(),
        grade=_mock_grader_for_calc,
        base_model_path=model_dir,
        settings=settings,
        output_dir=tmp_path / "stage2_out",
        device="cpu",
    )
    assert report["all_engineering_checks_passed"] is True
    assert report["item1_calibration"]["empty_patch_ok"] is True  # type: ignore[index]
    assert report["item1_calibration"]["reference_patch_ok"] is True  # type: ignore[index]
    assert report["item2_b0_smoke"]["tasks_run"] == 6  # type: ignore[index]
    assert report["item2_b0_smoke"]["nonzero_f2p_tasks"] == 6  # type: ignore[index]
    assert report["item3_temp_lora_g4"]["group_complete"] is True  # type: ignore[index]
    assert report["item3_temp_lora_g4"]["logprob_parity_ok"] is True  # type: ignore[index]
    assert report["item3_temp_lora_g4"]["checkpoint_roundtrip_ok"] is True  # type: ignore[index]


def test_wave2_sft_and_wave4_grpo_with_dev_eval_and_crash_resume(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo"
    base_sha, ref_patch = _make_git_repo_with_future_leak(src_repo)
    model_dir = _save_tiny_qwen3_checkpoint(tmp_path / "tiny_qwen3")

    # 1) Wave 2: SFT on mixed real_run + synthetic SFTSamples + dual export & parity check.
    dag_yaml = (
        "diagnosis: simple fix\n```yaml\nsteps:\n"
        "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
        "  - step: 2\n    agents:\n      - agent: coder\n        ref: [searcher]\n"
        "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
    )
    sft_samples = [
        SFTSample(
            source="real_run",
            instance_id="demo__1",
            episode_id="ep-1",
            turn=1,
            difficulty=Difficulty.EASY,
            prior_roles=(),
            visible_context="fix bug in add",
            target_output=dag_yaml,
            score_status="graded",
            grade=GraderResult(
                instance_id="demo__1",
                base_commit=base_sha,
                patch_sha256="h1",
                status="GRADED",
                f2p_passed=1,
                f2p_total=1,
                p2p_passed=1,
                p2p_total=1,
                resolved=True,
            ),
        ),
        SFTSample(
            source="synthetic",
            instance_id="demo__syn",
            episode_id="syn-1",
            turn=1,
            difficulty=Difficulty.EASY,
            prior_roles=(),
            visible_context="fix synthetic bug",
            target_output=dag_yaml,
            score_status="not_executed",
            grade=None,
        ),
    ]
    settings = TrainingSettings(
        model=ModelSettings(dtype="float32", rank=2, alpha=4),
        sft=SFTSettings(learning_rate=1e-3, epochs=2),
        grpo=GRPOSettings(
            learning_rate=1e-4,
            completion_budget=64,
            kl_beta=0.04,
            dev_eval_every_updates=1,
        ),
        harness=HarnessSettings(max_turns=1, main_max_tokens=6, sub_max_tokens=256),
    )

    sft_out = tmp_path / "wave2_b3"
    sft_report = run_sft_pipeline(
        sft_samples,
        base_model_path=model_dir,
        settings=settings,
        output_dir=sft_out,
        device="cpu",
        batch_size=2,
        verify_dual_export=True,
    )
    assert sft_report["dual_export_verified"] is True
    b3_merged = Path(str(sft_report["b3_merged_dir"]))
    assert (Path(str(sft_report["b3_sft_lora_dir"])) / "adapter_config.json").exists()
    assert b3_merged.exists()

    # Verify LocalQwen.from_loaded keeps model training mode intact after sample_for_grpo.
    from copatch_rl.training.model_setup import prepare_grpo_from_b3

    probe_model, probe_tok, _ = prepare_grpo_from_b3(settings, b3_merged, device="cpu")
    probe_model.train()
    probe_client = LocalQwen.from_loaded(probe_model, probe_tok, name="probe")
    sampled = probe_client.sample_for_grpo("system", "user", turn=1, max_tokens=4, temperature=1.0)
    assert probe_model.training is True
    assert len(sampled.generation.generated_ids) >= 1

    # 2) Wave 4: GRPO from b3_merged/ with simulated interruption after 1 group, then resume.
    train_tasks = [
        _make_task("train__1", base_sha, ref_patch, split="train"),
        _make_task("train__2", base_sha, ref_patch, split="train"),
    ]
    dev_tasks = [_make_task("dev__1", base_sha, ref_patch, split="dev")]
    ws_factory = _local_ws_factory(tmp_path / "ws_grpo", src_repo)

    # Create non-homogeneous rewards across the 4 episodes of each group so real GRPO updates fire.
    call_counter = {"n": 0}

    def _varying_grader(patch: PatchArtifact) -> GraderResult:
        call_counter["n"] += 1
        passed = 1 if (call_counter["n"] % 2 == 0) else 0
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=patch.image_tag,
            status="GRADED",
            f2p_passed=passed,
            f2p_total=1,
            p2p_passed=1,
            p2p_total=1,
            no_regression_tests=False,
            resolved=(passed == 1),
        )

    b3_dev = CheckpointMetrics(
        checkpoint_id="b3",
        resolved_count=0,
        mean_f2p=0.0,
        mean_total_tokens=99999.0,
        experiment_group=ExperimentGroup.B3.value,
        task_ids_sha256=task_list_sha256(dev_tasks),
        total_tasks=len(dev_tasks),
        graded_count=len(dev_tasks),
    )
    grpo_out = tmp_path / "wave4_grpo"

    # Run 1 group and stop (simulating interruption).
    rep_part1 = run_grpo_pipeline(
        train_tasks,
        dev_tasks,
        b3_merged_path=b3_merged,
        b3_dev_metrics=b3_dev,
        settings=settings,
        workspace_factory=ws_factory,
        sub_model=_MockSubModel(),
        grade=_varying_grader,
        output_dir=grpo_out,
        epochs=1.0,
        max_groups=1,
        device="cpu",
        resume=True,
    )
    assert rep_part1["counters"]["sampled_groups"] == 1  # type: ignore[index]
    assert rep_part1["updates_completed"] == 1
    assert rep_part1["reference_digest_verified"] is True

    # Resume and run group 2 without re-running group 1!
    rep_part2 = run_grpo_pipeline(
        train_tasks,
        dev_tasks,
        b3_merged_path=b3_merged,
        b3_dev_metrics=b3_dev,
        settings=settings,
        workspace_factory=ws_factory,
        sub_model=_MockSubModel(),
        grade=_varying_grader,
        output_dir=grpo_out,
        epochs=1.0,
        max_groups=2,
        device="cpu",
        resume=True,
    )
    assert rep_part2["counters"]["sampled_groups"] == 2  # type: ignore[index]
    assert rep_part2["updates_completed"] == 2
    assert rep_part2["reference_digest_verified"] is True
    assert rep_part2["selection_status"] in ("selected_b4", "keep_b3")
    assert rep_part2["b4_best_adapter_dir"] is not None
    assert (Path(str(rep_part2["b4_best_adapter_dir"])) / "adapter_config.json").exists()

    metric_lines = [
        json.loads(line)
        for line in (grpo_out / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [m["group_index"] for m in metric_lines] == [0, 1]
    assert all(m["mean_kl"] >= 0.0 for m in metric_lines)


def test_cloud_scripts_cli_help() -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for name in (
        "cloud_preflight.py",
        "run_stage2_preflight.py",
        "run_wave_eval.py",
        "run_wave2_sft.py",
        "run_wave4_grpo.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(scripts_dir / name), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{name} --help failed: {proc.stderr}"
