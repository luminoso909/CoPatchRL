from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from copatch_rl.contracts import (
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    GraderResult,
    MainGeneration,
    PatchArtifact,
    Role,
    RunConfig,
    TaskSpec,
    TesterStatus,
    Trajectory,
    TurnOutcome,
)
from copatch_rl.training.config import load_training_settings
from copatch_rl.training.rollout import (
    GroupVarianceKind,
    TrainingAdapter,
    classify_group_variance,
    group_advantages,
)

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from copatch_rl.training import grpo_adapter, model_setup, sft  # noqa: E402


@pytest.fixture
def task() -> TaskSpec:
    return TaskSpec(
        instance_id="pandas-dev__pandas-42",
        repo="pandas-dev/pandas",
        base_commit="base42",
        problem_statement="Fix merge edge case.",
        split="train",
        source="swe_gym",
        difficulty=Difficulty.MEDIUM,
        difficulty_basis="patch_size",
    )


def _valid_turn(turn: int = 1, nodes: int = 4, edges: int = 3, steps: int = 3) -> TurnOutcome:
    roles = (Role.SEARCHER, Role.REVIEWER, Role.CODER, Role.TESTER)[:nodes]
    return TurnOutcome(
        turn=turn,  # type: ignore[arg-type]
        yaml_parsed=True,
        dag_valid=True,
        num_nodes=nodes,
        num_edges=edges,
        num_steps=steps,
        roles=roles,
        tester_status=TesterStatus.REPRO_VERIFIED_PASS,
        early_stopped=True,
    )


def _gen(
    turn: int,
    token: int,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    enable_thinking: bool = False,
) -> MainGeneration:
    return MainGeneration(
        turn=turn,  # type: ignore[arg-type]
        input_ids=(2, turn + 4),
        generated_ids=(token, 1),
        old_logprobs=(-1.0, -1.0),
        loss_mask=(True, False),
        generation_params={
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "enable_thinking": enable_thinking,
            "logprob_convention": "behavior_temperature_full_vocab",
            "grpo_eligible": True,
        },
    )


class FixtureRunner:
    def __init__(
        self,
        turns: tuple[MainGeneration, ...],
        *,
        delivery_fault_once: bool = False,
        turn_outcomes: tuple[TurnOutcome, ...] | None = None,
    ) -> None:
        self.turns = turns
        self.delivery_fault_once = delivery_fault_once
        self.turn_outcomes = turn_outcomes or (_valid_turn(1),)

    def run_episode(
        self, task: TaskSpec, config: RunConfig, *, episode_id: str, group_id: str
    ) -> EpisodeRecord:
        if hasattr(self, "record"):
            raise AssertionError("runner reused")
        retry = int(episode_id.rsplit("-", 1)[1])
        fault = self.delivery_fault_once and retry == 0
        patch = PatchArtifact(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_text="diff --git a/a.py b/a.py\n",
            patch_sha256=f"sha-{episode_id}",
            is_empty=False,
            changed_files=("a.py",),
            apply_verified=not fault,
            verification_error="simulated apply mismatch" if fault else None,
        )
        self.record = EpisodeRecord(
            instance_id=task.instance_id,
            run_id=episode_id,
            episode_id=episode_id,
            root_session_id=f"{episode_id}-main",
            group_id=group_id,
            experiment_group=config.experiment_group,
            policy_version=config.policy_version,
            base_commit=task.base_commit,
            model_revisions={Role.MAIN: "b3-merged", Role.CODER: "qwen3-8b-awq"},
            ended_by=ErrorCode.DELIVERY_FAULT if fault else ErrorCode.EARLY_STOPPED,
            turns=self.turn_outcomes,
            patch=patch,
        )
        self.task, self.config = task, config
        return self.record

    def trajectory(self, episode_id: str, *, for_grpo: bool = True) -> Trajectory:
        assert episode_id == self.record.episode_id and for_grpo
        if not self.turns:
            raise ValueError("trace unavailable")
        return Trajectory(
            episode=self.record,
            base_commit=self.task.base_commit,
            env_seed=self.config.seed,
            main_generations=self.turns,
        )


def _grader(
    fault_once: bool = False, homogeneous: bool = False
) -> Callable[[PatchArtifact], GraderResult]:
    seen: set[str] = set()

    def grade(patch: PatchArtifact) -> GraderResult:
        slot = int(patch.patch_sha256.rsplit("-", 2)[1])
        if fault_once and slot == 0 and patch.patch_sha256 not in seen:
            seen.add(patch.patch_sha256)
            return GraderResult(
                instance_id=patch.instance_id,
                base_commit=patch.base_commit,
                patch_sha256=patch.patch_sha256,
                status="INFRA_ERROR",
            )
        f2p = 4 if homogeneous or slot % 2 == 0 else 1
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="GRADED",
            f2p_passed=f2p,
            f2p_total=4,
            p2p_passed=4,
            p2p_total=4,
            resolved=(f2p == 4),
        )

    return grade


def test_training_toml_and_group_advantages() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "training.toml"
    settings = load_training_settings(path)
    assert settings.grpo.group_size == 4
    assert settings.grpo.kl_beta == 0.04
    assert settings.grpo.top_k == 0 and settings.grpo.top_p == 1.0
    assert settings.grpo.enable_thinking is False
    assert group_advantages((1.0, 0.0, 1.0, 0.0)) == pytest.approx((1, -1, 1, -1))
    assert group_advantages((2.0,) * 4) == (0.0,) * 4


def test_rollout_retries_grader_and_delivery_faults_and_classifies_variance(task: TaskSpec) -> None:
    config = RunConfig(
        experiment_group=ExperimentGroup.B4, mode="local", policy_version="b4-v0", seed=8
    )
    adapter = TrainingAdapter(lambda *_: FixtureRunner((_gen(1, 3),)), _grader(fault_once=True))
    group = adapter.sample_group(task, config, group_id="retry-grader")
    assert group.complete and len(group.attempts) == 5
    assert group.attempts[0].episode.reward is None
    assert group.attempts[0].episode.patch == group.attempts[1].episode.patch
    assert classify_group_variance(group) == GroupVarianceKind.CODE_SCORE_DIFF

    # Delivery fault on slot 0 retry 0 triggers full episode rerun (new patch on retry 1)
    delivery_adapter = TrainingAdapter(
        lambda _t, _c, ep_id: FixtureRunner((_gen(1, 3),), delivery_fault_once=("-0-0" in ep_id)),
        _grader(),
    )
    delivery_group = delivery_adapter.sample_group(task, config, group_id="retry-delivery")
    assert delivery_group.complete and len(delivery_group.attempts) == 5
    assert delivery_group.attempts[0].episode.ended_by == ErrorCode.DELIVERY_FAULT
    assert delivery_group.attempts[0].episode.reward is None

    # Same code score (all resolved) but different topology -> AUX_ONLY_DIFF
    aux_adapter = TrainingAdapter(
        lambda _t, _c, ep_id: FixtureRunner(
            (_gen(1, 3),),
            turn_outcomes=(
                _valid_turn(1, nodes=4, edges=3, steps=3)
                if "-0-" in ep_id
                else _valid_turn(1, nodes=5, edges=4, steps=3),
            ),
        ),
        _grader(homogeneous=True),
    )
    aux_group = aux_adapter.sample_group(task, config, group_id="aux-only")
    assert classify_group_variance(aux_group) == GroupVarianceKind.AUX_ONLY_DIFF

    # Exhausted retries -> INCOMPLETE
    incomplete = adapter.sample_group(task, config, max_infra_retries=0, group_id="incomplete")
    assert not incomplete.complete
    assert classify_group_variance(incomplete) == GroupVarianceKind.INCOMPLETE


def test_grpo_serial_from_b3_zero_vram_nonnegative_kl_and_li_normalization(
    task: TaskSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(18)
    base_dir = tmp_path / "base"
    cfg = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
    )
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(base_dir)
    fake_tok = SimpleNamespace(chat_template="fixture", save_pretrained=Mock())
    monkeypatch.setattr(model_setup.AutoTokenizer, "from_pretrained", Mock(return_value=fake_tok))

    settings = load_training_settings(Path(__file__).resolve().parents[1] / "configs/training.toml")
    settings = settings.model_copy(
        update={
            "model": settings.model.model_copy(update={"dtype": "float32", "rank": 2}),
            "grpo": settings.grpo.model_copy(
                update={"learning_rate": 0.02, "completion_budget": 16}
            ),
        }
    )

    # Stage 4: SFT -> export b3_merged
    b3_model, tok, sft_opt = model_setup.prepare_sft_training(settings, base_dir)
    sft.sft_step(b3_model, sft_opt, [sft.SFTDecision((1, 4, 5), (6, 7), (True, True))])
    b3_artifacts = model_setup.export_b3_artifacts(b3_model, tok, tmp_path / "b3")

    # Stage 5: Serial GRPO starting from b3_merged (initial LoRA delta == 0 -> initial KL == 0)
    grpo_model, _, grpo_opt = model_setup.prepare_grpo_from_b3(settings, b3_artifacts.merged_dir)
    ref_digest = model_setup.reference_weights_digest(grpo_model)

    probe = _gen(1, 7)
    with torch.no_grad():
        init_cur = grpo_adapter.main_logprobs(grpo_model.eval(), probe)
        init_ref = grpo_adapter.ref_main_logprobs(grpo_model.eval(), probe)
        assert torch.allclose(init_cur, init_ref, atol=1e-6)
        assert grpo_adapter.schulman_kl(init_cur, init_ref).item() == pytest.approx(0.0, abs=1e-6)

    run = RunConfig(
        experiment_group=ExperimentGroup.B4, mode="local", policy_version="b4-step0", seed=4
    )

    def make_synced_runner(
        ep_count: list[int], *, vary_turns: bool = True
    ) -> Callable[..., FixtureRunner]:
        def _runner(*_args: object) -> FixtureRunner:
            slot = len(ep_count)
            ep_count.append(slot)
            # Vary turn count (1 turn vs 2 turns) to exercise per-episode L_i normalization
            num_turns = (1 if slot % 2 == 0 else 2) if vary_turns else 1
            turns: list[MainGeneration] = []
            grpo_model.eval()
            with torch.no_grad():
                for t in range(1, num_turns + 1):
                    proto = _gen(t, 8 + slot + t)
                    lp = grpo_adapter.main_logprobs(grpo_model, proto)
                    turns.append(proto.model_copy(update={"old_logprobs": (lp.item(), -1.0)}))
            return FixtureRunner(
                tuple(turns),
                turn_outcomes=tuple(
                    _valid_turn(t)
                    if t == num_turns
                    else TurnOutcome(
                        turn=t,  # type: ignore[arg-type]
                        yaml_parsed=True,
                        dag_valid=True,
                        num_nodes=4,
                        num_edges=3,
                        num_steps=3,
                        roles=(Role.SEARCHER, Role.REVIEWER, Role.CODER, Role.TESTER),
                        tester_status=TesterStatus.REPRO_FAILED_ON_CANDIDATE,
                        early_stopped=False,
                    )
                    for t in range(1, num_turns + 1)
                ),
            )

        return _runner

    # Update 1: initial KL is 0; LoRA updates; frozen b3_merged base digest unchanged!
    pre = {name: p.detach().clone() for name, p in grpo_model.named_parameters()}
    adapter1 = TrainingAdapter(make_synced_runner([]), _grader())
    step1 = grpo_adapter.sample_and_update(
        grpo_model, grpo_opt, adapter1, task, run, settings=settings.grpo, group_id="step-1"
    )
    assert step1.updated is True
    assert step1.variance_kind == GroupVarianceKind.CODE_SCORE_DIFF
    assert step1.per_episode_active_tokens == (1, 2, 1, 2)
    assert step1.active_tokens == 6
    assert step1.mean_kl is not None and step1.mean_kl == pytest.approx(0.0, abs=1e-6)
    assert step1.grad_norm is not None and step1.grad_norm > 0
    assert step1.reference_digest == ref_digest
    assert any(
        not torch.equal(p, pre[name])
        for name, p in grpo_model.named_parameters()
        if p.requires_grad
    )
    assert all(
        torch.equal(p, pre[name])
        for name, p in grpo_model.named_parameters()
        if not p.requires_grad
    )

    # Update 2: policy has moved away from B3 -> non-negative Schulman KL is now strictly > 0!
    adapter2 = TrainingAdapter(make_synced_runner([]), _grader())
    step2 = grpo_adapter.sample_and_update(
        grpo_model, grpo_opt, adapter2, task, run, settings=settings.grpo, group_id="step-2"
    )
    assert step2.updated is True
    assert step2.mean_kl is not None and step2.mean_kl > 0.0
    assert step2.reference_digest == ref_digest

    # Homogeneous group -> skipped with zero weight change
    snap = [p.detach().clone() for p in grpo_model.parameters()]
    homo = TrainingAdapter(make_synced_runner([], vary_turns=False), _grader(homogeneous=True))
    step_noop = grpo_adapter.sample_and_update(
        grpo_model, grpo_opt, homo, task, run, settings=settings.grpo, group_id="homo-skip"
    )
    assert not step_noop.updated and step_noop.variance_kind == GroupVarianceKind.HOMOGENEOUS
    assert all(torch.equal(p, old) for p, old in zip(grpo_model.parameters(), snap, strict=True))

    # Mismatched old_logprobs rejected without modifying weights
    wrong = TrainingAdapter(lambda *_: FixtureRunner((_gen(1, 10),)), _grader())
    with pytest.raises(ValueError, match="Old logprobs"):
        grpo_adapter.sample_and_update(
            grpo_model, grpo_opt, wrong, task, run, settings=settings.grpo, group_id="bad-lp"
        )
    assert all(torch.equal(p, old) for p, old in zip(grpo_model.parameters(), snap, strict=True))


def test_untruncated_sampling_and_rejects_qwen_default_top_k_top_p() -> None:
    torch.manual_seed(2)
    model = model_setup.attach_main_lora(
        transformers.Qwen3ForCausalLM(
            transformers.Qwen3Config(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=32,
                eos_token_id=None,
            )
        ),
        target_modules=("q_proj",),
        rank=2,
    )
    turn = grpo_adapter.sample_main_turn(
        model,
        (1, 2, 3),
        turn=1,
        max_tokens=4,
        temperature=1.0,
        generator=torch.Generator().manual_seed(17),
    )
    assert turn.generation_params["top_k"] == 0
    assert turn.generation_params["top_p"] == 1.0
    assert turn.generation_params["enable_thinking"] is False

    mask = (True, False, True, True)
    masked = turn.model_copy(update={"loss_mask": mask})
    with torch.no_grad():
        measured = grpo_adapter.main_logprobs(model.eval(), masked)
        expected = []
        for i, tok in enumerate(turn.generated_ids):
            prefix = torch.tensor([turn.input_ids + turn.generated_ids[:i]])
            scores = model(input_ids=prefix, use_cache=False).logits[0, -1].float()
            expected.append(torch.log_softmax(scores / 1.0, dim=-1)[tok].item())
    torch.testing.assert_close(
        torch.tensor(turn.old_logprobs), torch.tensor(expected), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        measured, torch.tensor(expected)[torch.tensor(mask)], atol=1e-5, rtol=0
    )

    # Rejects Qwen3 defaults (top_k=20, top_p=0.95, enable_thinking=True) and do_sample=False
    for bad_patch in (
        {"top_k": 20},
        {"top_p": 0.95},
        {"enable_thinking": True},
        {"do_sample": False},
        {"old_logprob_source": "aligned_full_sequence_post_sample"},
    ):
        with pytest.raises(ValueError, match="untruncated sampled logprobs"):
            grpo_adapter.main_logprobs(
                model,
                turn.model_copy(
                    update={"generation_params": {**turn.generation_params, **bad_patch}}
                ),
            )


def test_dev_checkpoint_selection_rule_order_and_b3_fallback() -> None:
    b3 = grpo_adapter.CheckpointMetrics(
        "b3", resolved_count=6, mean_f2p=0.40, mean_total_tokens=9000
    )

    # Zero updated checkpoints -> no_updated_checkpoint
    sel_none = grpo_adapter.select_best_checkpoint(
        b3, [grpo_adapter.CheckpointMetrics("ckpt-0", 7, 0.50, 8000, updates_completed=0)]
    )
    assert sel_none.status == "no_updated_checkpoint" and sel_none.best_candidate is None

    # Tie on resolved & mean_f2p -> lower mean_total_tokens wins
    c1 = grpo_adapter.CheckpointMetrics("ckpt-20", 7, 0.45, 9500, updates_completed=20)
    c2 = grpo_adapter.CheckpointMetrics("ckpt-40", 7, 0.45, 8100, updates_completed=40)
    sel_win = grpo_adapter.select_best_checkpoint(b3, [c1, c2])
    assert sel_win.status == "selected_b4" and sel_win.beats_b3
    assert sel_win.recommended_id == "ckpt-40"

    # Full tie with B3 -> keep_b3
    tie = grpo_adapter.CheckpointMetrics("ckpt-20", 6, 0.40, 9000, updates_completed=20)
    sel_tie = grpo_adapter.select_best_checkpoint(b3, [tie])
    assert sel_tie.status == "keep_b3" and not sel_tie.beats_b3 and sel_tie.recommended_id == "b3"
