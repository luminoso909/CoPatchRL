"""CPU-only dual B3 LoRA regression tests. All models, tasks and grades are fixtures."""

import hashlib
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

from copatch_rl import pipelines
from copatch_rl.contracts import (
    EpisodeRecord,
    GraderResult,
    PatchArtifact,
    TaskSpec,
    Trajectory,
    TurnOutcome,
)
from copatch_rl.models.project import LocalQwen
from copatch_rl.training.config import GRPOSettings, ModelSettings, TrainingSettings
from copatch_rl.training.reward import compute_episode_reward
from copatch_rl.training.rollout import RolloutGroup

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
hf = pytest.importorskip("transformers")

from copatch_rl.training import grpo_adapter as grpo  # noqa: E402
from copatch_rl.training import model_setup as setup  # noqa: E402
from copatch_rl.training.checkpoint import CheckpointError, load_checkpoint  # noqa: E402


@pytest.fixture
def toy_b3(tmp_path):
    from tokenizers import Tokenizer, models

    base, adapter = tmp_path / "base", tmp_path / "b3"
    settings = TrainingSettings(
        model=ModelSettings(dtype="float32", rank=2, alpha=4, target_modules=("v_proj",)),
        grpo=GRPOSettings(learning_rate=0.05, dev_eval_every_updates=1),
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(18)
        model = hf.Qwen3ForCausalLM(
            hf.Qwen3Config(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=32,
            )
        )
        model.save_pretrained(base)
        tokenizer = hf.PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")),
            unk_token="<unk>",
            pad_token="<unk>",
            chat_template="{{ messages[0]['content'] }}",
        )
        tokenizer.save_pretrained(base)
        model = setup.attach_main_lora(model, target_modules=("v_proj",), rank=2, alpha=4)
        for name, param in model.named_parameters():
            if ".lora_B." in name:
                # Give B3 a nonzero delta so accidentally disabling both adapters fails the test.
                param.normal_(std=0.1)
        model.save_pretrained(adapter)
    return settings, base, adapter


def _sample(model, seed=1):
    return grpo.sample_main_turn(
        model,
        (1, 2, 3),
        turn=1,
        max_tokens=3,
        temperature=1.0,
        generator=torch.Generator().manual_seed(seed),
    )


def _logits(model):
    with torch.no_grad():
        return model.eval()(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False).logits.clone()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_dual_zero_step_and_reference_exception_restore(toy_b3, monkeypatch, dtype):
    settings, base, adapter = toy_b3
    settings = settings.model_copy(
        update={"model": settings.model.model_copy(update={"dtype": dtype})}
    )
    model, _, _ = setup.prepare_grpo_from_b3_lora(settings, base, adapter)
    assert model.get_input_embeddings().weight.dtype == getattr(torch, dtype)
    for name, policy in model.named_parameters():
        if ".default." in name:
            twin = model.get_parameter(name.replace(".default.", ".b3_ref."))
            assert torch.equal(policy, twin) and policy.data_ptr() != twin.data_ptr()
            # Earlier episodes in the same GRPO group can already have gradients.
            policy.grad = torch.ones_like(policy)
    turn = _sample(model)
    current = grpo.main_logprobs(model.eval(), turn)
    ref = grpo.ref_main_logprobs(model, turn)
    assert torch.equal(current, ref)
    assert torch.count_nonzero(grpo.schulman_kl(current, ref)) == 0
    with model.disable_adapter():
        assert not torch.equal(grpo.main_logprobs(model, turn), ref)

    def fail_on_reference(model, turn):
        assert model.active_adapter == "b3_ref" and not torch.is_grad_enabled()
        ref_params = [p for n, p in model.named_parameters() if ".b3_ref." in n]
        assert ref_params and all(not p.requires_grad and p.grad is None for p in ref_params)
        raise RuntimeError("injected reference forward failure")

    monkeypatch.setattr(grpo, "main_logprobs", fail_on_reference)
    with pytest.raises(RuntimeError, match="injected reference forward failure"):
        grpo.ref_main_logprobs(model, turn)
    assert model.active_adapter == "default"
    for name, p in model.named_parameters():
        assert p.requires_grad == (".default." in name)
        if p.requires_grad:
            assert torch.equal(p.grad, torch.ones_like(p))
        else:
            assert p.grad is None


def _toy_group(model, task, config, *, group_id, **_):
    traces = []
    outcome = TurnOutcome(turn=1, yaml_parsed=True, dag_valid=True, num_nodes=2, num_steps=2)
    for i in range(4):
        patch = PatchArtifact(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=f"mock{i}",
            patch_text="fixture",
            is_empty=False,
            apply_verified=True,
        )
        grade = GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            status="GRADED",
            f2p_total=1,
            f2p_passed=i % 2,
            p2p_total=1,
            p2p_passed=1,
            resolved=bool(i % 2),
        )
        score = compute_episode_reward((outcome,), grade, task.difficulty)
        episode = EpisodeRecord(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            run_id="toy",
            episode_id=f"toy-{i}",
            root_session_id=f"root-{i}",
            group_id=group_id,
            experiment_group=config.experiment_group,
            policy_version=config.policy_version,
            ended_by="MAX_TURNS_REACHED",
            turns=(outcome,),
            grade=grade,
            patch=patch,
            reward=score.total,
            reward_breakdown=score,
        )
        traces.append(
            Trajectory(
                episode=episode,
                base_commit=task.base_commit,
                env_seed=config.seed,
                main_generations=(_sample(model, seed=i),),
            )
        )
    return RolloutGroup(group_id, 4, (), tuple(traces))


def test_dual_grpo_update_resume_and_standalone_snapshot(toy_b3, tmp_path: Path, monkeypatch):
    settings, base, adapter = toy_b3
    model, tok, optimizer = setup.prepare_grpo_from_b3_lora(*toy_b3)
    digest = setup.reference_weights_digest(model)
    initial_logits = _logits(model)
    initial_policy = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    turn = _sample(model)
    reference = grpo.ref_main_logprobs(model, turn)
    task = TaskSpec(
        instance_id="toy_train",
        repo="toy/project",
        base_commit="toy-base",
        problem_statement="Synthetic fixture",
        split="train",
        source="local_fixture",
        difficulty="easy",
        difficulty_basis="fixture",
    )
    # Only the in-memory placeholder triggers the production snapshot branch. No benchmark is read.
    dev = task.model_copy(update={"instance_id": "toy_placeholder", "split": "dev"})
    metrics = grpo.CheckpointMetrics("b3", 0, 0, 0)
    prepare = Mock(return_value=(model, tok, optimizer))
    with monkeypatch.context() as m:
        m.setattr(setup, "prepare_grpo_from_b3_lora", prepare)
        m.setattr(
            pipelines.TrainingAdapter,
            "sample_group",
            lambda _, *a, **kw: _toy_group(model, *a, **kw),
        )
        m.setattr(pipelines, "run_batch_evaluation", Mock(return_value={}))
        m.setattr(
            grpo,
            "parse_dev_checkpoint_metrics",
            Mock(return_value=grpo.CheckpointMetrics("b4-u0001", 1, 1, 1, updates_completed=1)),
        )
        report = pipelines.run_grpo_pipeline(
            [task],
            [dev],
            base_model_path=base,
            b3_lora_path=adapter,
            b3_dev_metrics=metrics,
            settings=settings,
            workspace_factory=Mock(),
            sub_model=Mock(),
            grade=Mock(),
            output_dir=tmp_path / "run",
            max_groups=1,
            device="cpu",
        )
    prepare.assert_called_once_with(settings, base, adapter, device="cpu")
    assert report["updates_completed"] == 1 and model.active_adapter == "default"
    assert any(
        not torch.equal(p, initial_policy[n])
        for n, p in model.named_parameters()
        if p.requires_grad
    )
    assert setup.reference_weights_digest(model) == digest
    assert not torch.equal(_logits(model), initial_logits)
    assert torch.equal(grpo.ref_main_logprobs(model, turn), reference)
    assert grpo.schulman_kl(grpo.main_logprobs(model, turn), reference).mean() > 0

    snap = Path(report["b4_best_adapter_dir"])
    assert (snap / "adapter_config.json").is_file()
    assert (snap / "adapter_model.safetensors").is_file()
    assert not (snap / "b3_ref").exists()
    reloaded = LocalQwen(base, device="cpu", adapter_path=snap, dtype="float32")
    assert set(reloaded.model.peft_config) == {"default"}
    assert torch.equal(_logits(reloaded.model), _logits(model))

    checkpoint = Path(report["latest_checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = payload["identity"]
    assert identity["base_model_path"] == str(base) and identity["b3_lora_path"] == str(adapter)
    for filename, key in (
        ("adapter_model.safetensors", "b3_lora_sha256"),
        ("adapter_config.json", "b3_lora_config_sha256"),
    ):
        assert identity[key] == hashlib.sha256((adapter / filename).read_bytes()).hexdigest()
    assert payload["reference_digest"] == digest
    restored, _, fresh_opt = setup.prepare_grpo_from_b3_lora(*toy_b3)
    assert not fresh_opt.state and optimizer.state
    assert load_checkpoint(checkpoint, restored, fresh_opt, identity=identity).global_step == 1
    for name, p in restored.named_parameters():
        assert torch.equal(p, model.get_parameter(name))
    torch.testing.assert_close(fresh_opt.state_dict(), optimizer.state_dict(), atol=0, rtol=0)
    with torch.no_grad():
        next(p for n, p in restored.named_parameters() if ".b3_ref." in n).add_(1.0)
    assert setup.reference_weights_digest(restored) != digest
    with pytest.raises(CheckpointError, match="reference"):
        load_checkpoint(checkpoint, restored, fresh_opt, identity=identity)


@pytest.mark.parametrize(
    "flags",
    [(), ("base-model",), ("b3-lora",), ("b3-merged", "base-model"), ("b3-merged", "b3-lora")],
)
def test_grpo_cli_and_pipeline_reject_invalid_sources(flags, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_wave4_grpo.py"
    argv = [arg for flag in flags for arg in ("--" + flag, str(tmp_path))]
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script))["main"]([*argv, "--b3-dev-summary", "unused"])
    assert exc.value.code == 2

    paths = {
        "base-model": "base_model_path",
        "b3-lora": "b3_lora_path",
        "b3-merged": "b3_merged_path",
    }
    with pytest.raises(ValueError, match="either b3_merged_path"):
        pipelines.run_grpo_pipeline(
            [Mock(split="train", instance_id="toy")],
            [],
            **{paths[flag]: tmp_path for flag in flags},
            b3_dev_metrics=grpo.CheckpointMetrics("b3", 0, 0.0, 0.0),
            settings=TrainingSettings(),
            workspace_factory=Mock(),
            sub_model=Mock(),
            grade=Mock(),
            output_dir=tmp_path,
        )
