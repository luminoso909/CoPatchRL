from collections.abc import Callable
from pathlib import Path

import pytest

from copatch_rl.contracts import (
    Budget,
    EpisodeRecord,
    ErrorCode,
    GraderResult,
    MainGeneration,
    Role,
    RunConfig,
    TaskSpec,
    Trajectory,
)
from copatch_rl.training.config import GRPOSettings, load_training_settings
from copatch_rl.training.rollout import TrainingAdapter, group_advantages

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")


@pytest.fixture
def task() -> TaskSpec:
    return TaskSpec(
        task_id="count-positive",
        split="train",
        task_family="count",
        difficulty="easy",
        kind="function_impl",
        source_revision="fixture",
        initial_snapshot="initial",
        private_suite_id="private-count",
        description="Count positive numbers",
        entrypoint="solution:count_positive",
        allowed_files=("solution.py",),
        public_suite_id="public-count",
        budget=Budget(
            max_main_steps=3,
            max_sub_calls=1,
            max_public_tests=1,
            max_code_revisions=1,
            max_generated_tokens=4,
            wall_time_seconds=30,
        ),
    )


class FixtureRunner:
    def __init__(self, turns: tuple[MainGeneration, ...]):
        self.turns = turns

    def run_episode(
        self, task: TaskSpec, config: RunConfig, *, episode_id: str, group_id: str
    ) -> EpisodeRecord:
        if hasattr(self, "record"):
            raise AssertionError("runner reused")
        slot = int(episode_id.rsplit("-", 2)[1])
        delegated = Role.PLANNER if slot % 2 else Role.CODER
        self.record = EpisodeRecord(
            task_id=task.task_id,
            run_id=episode_id,
            episode_id=episode_id,
            root_session_id=f"{episode_id}-main",
            group_id=group_id,
            policy_version=config.policy_version,
            model_revisions={Role.MAIN: "r1", delegated: "r2"},
            final_snapshot_id=episode_id,
            ended_by=ErrorCode.SUBMITTED,
            cost_usd=0,
        )
        self.task, self.config = task, config
        return self.record

    def trajectory(self, episode_id: str, *, for_grpo: bool = True) -> Trajectory:
        assert episode_id == self.record.episode_id and for_grpo
        if not self.turns:
            raise ValueError("trace unavailable")
        return Trajectory(
            episode=self.record,
            initial_snapshot=self.task.initial_snapshot,
            env_seed=self.config.seed,
            main_generations=self.turns,
            observations=(),
        )


def _turn(step: int, token: int) -> MainGeneration:
    return MainGeneration(
        main_step=step,
        input_ids=(2, step + 4),
        generated_ids=(token, 1),
        old_logprobs=(-1.0, -1.0),
        loss_mask=(True, False),
        generation_params={
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 1.0,
            "logprob_convention": "behavior_temperature_top_p",
            "grpo_eligible": True,
        },
    )


def _grader(fault_once: bool = False, homogeneous: bool = False) -> Callable:
    def grade(snapshot_id: str, task_id: str) -> GraderResult:
        index, retry = map(int, snapshot_id.rsplit("-", 2)[1:])
        if fault_once and (index, retry) == (0, 0):
            status = ErrorCode.INFRA_ERROR
        else:
            status = "SUCCESS" if homogeneous or index % 2 == 0 else ErrorCode.TEST_FAILED
        return GraderResult(task_id=task_id, submitted_snapshot_id=snapshot_id, status=status)

    return grade


def test_template_and_group_advantages() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "training.example.toml"
    settings = load_training_settings(path)
    assert settings.grpo.group_size == 4
    assert group_advantages((1.0, 0.0, 1.0, 0.0)) == pytest.approx((1, -1, 1, -1))
    assert group_advantages((1.0,) * 4) == (0.0,) * 4
    assert group_advantages((0.0,) * 4) == (0.0,) * 4


def test_rollout_accounts_for_infra_retry_and_trace_failure(task: TaskSpec) -> None:
    config = RunConfig(mode="local", policy_version="old", seed=8)
    adapter = TrainingAdapter(lambda *_: FixtureRunner((_turn(0, 3),)), _grader(fault_once=True))
    result = adapter.sample_group(task, config, group_id="retry-test")
    assert result.complete
    assert [trace.episode.reward for trace in result.trajectories] == [1, 0, 1, 0]
    assert len(result.attempts) == 5
    assert result.attempts[0].episode.reward is None
    assert len({item.episode.root_session_id for item in result.attempts}) == 5
    assert {trace.env_seed for trace in result.trajectories} == {config.seed}
    assert {trace.initial_snapshot for trace in result.trajectories} == {task.initial_snapshot}
    exhausted = adapter.sample_group(task, config, max_infra_retries=0, group_id="no-retry")
    assert not exhausted.complete and len(exhausted.trajectories) == 3

    missing = TrainingAdapter(lambda *_: FixtureRunner(()), _grader())
    result = missing.sample_group(task, config, group_id="no-trace")
    assert not result.complete and len(result.attempts) == 4
    assert all(
        attempt.trace_error and attempt.episode.reward is not None for attempt in result.attempts
    )


def test_grpo_numeric_update_and_noop_groups(task: TaskSpec) -> None:
    from copatch_rl.training.grpo_adapter import (
        grpo_step,
        main_logprobs,
        sample_and_update,
    )
    from copatch_rl.training.model_setup import (
        attach_main_lora,
        trainable_main_parameters,
    )

    torch.manual_seed(18)
    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    model = attach_main_lora(
        transformers.Qwen3ForCausalLM(config),
        target_modules=("q_proj", "v_proj"),
        rank=2,
    )
    optimizer = torch.optim.AdamW(trainable_main_parameters(model), lr=0.02)
    run = RunConfig(mode="local", policy_version="old", seed=4)

    def rollout_runner(*_args: object) -> FixtureRunner:
        slot = len(created)
        created.append(slot)
        turns = []
        model.eval()
        with torch.no_grad():
            for step in range(2):
                prototype = _turn(step, 8 + slot + step)
                result = main_logprobs(model, prototype)
                turns.append(prototype.model_copy(update={"old_logprobs": (result.item(), -1.0)}))
        return FixtureRunner(tuple(turns))

    created: list[int] = []
    adapter = TrainingAdapter(rollout_runner, _grader())
    pre = {name: p.detach().clone() for name, p in model.named_parameters()}
    result = sample_and_update(
        model,
        optimizer,
        adapter,
        task,
        run,
        settings=GRPOSettings(completion_budget=4, temperature=0.7),
        group_id="real-math",
    )
    assert result.loss is not None and result.active_tokens == 8
    assert result.advantages == pytest.approx((1, -1, 1, -1))
    assert any(
        not torch.equal(p, pre[name]) for name, p in model.named_parameters() if p.requires_grad
    )
    assert all(
        torch.equal(p, pre[name]) for name, p in model.named_parameters() if not p.requires_grad
    )

    pre = [param.detach().clone() for param in model.parameters()]
    adapter = TrainingAdapter(rollout_runner, _grader(homogeneous=True))
    group = adapter.sample_group(task, run, group_id="zero-task-advantage")
    result = grpo_step(model, optimizer, group, completion_budget=4)
    assert result.loss is None and result.advantages == (0.0,) * 4
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), pre, strict=True))

    wrong = TrainingAdapter(lambda *_: FixtureRunner((_turn(0, 10),)), _grader())
    group = wrong.sample_group(task, run, group_id="wrong-old")
    with pytest.raises(ValueError, match="Old logprobs"):
        grpo_step(model, optimizer, group, completion_budget=4)
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), pre, strict=True))


def test_logprobs_match_b_local_sampling() -> None:
    from dataclasses import replace

    from copatch_rl.contracts import Message, ToolName, TraceContext
    from copatch_rl.training.grpo_adapter import main_logprobs
    from copatch_rl.training.model_setup import attach_main_lora

    local = pytest.importorskip("copatch_rl.models.local_qwen")
    tokenizers = pytest.importorskip("tokenizers")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        config = transformers.Qwen3Config(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
        model = attach_main_lora(
            transformers.Qwen3ForCausalLM(config),
            target_modules=("q_proj",),
            rank=2,
        )
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "user": 1, "assistant": 2}, unk_token="[UNK]"),
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    wrapped = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    wrapped.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant"
    )
    settings = local.LocalConfig(
        model_id="tiny-random",
        revision="seed-2",
        role_group="main",
        do_sample=True,
        temperature=0.7,
        top_p=1.0,
        max_new_tokens=4,
    )
    run = RunConfig(mode="local", policy_version="tiny", seed=17)
    trace = TraceContext(episode_id="e", session_id="s", main_step=0, policy_version="tiny")
    messages = [Message(role="user", content="Count positives.")]
    client = local.LocalModelClient(settings, model=model, tokenizer=wrapped)
    result = client.generate(Role.MAIN, messages, [ToolName.SUBMIT], run, trace)
    assert result.main_generation is not None and client.model is model
    with torch.no_grad():
        probabilities = main_logprobs(model.eval(), result.main_generation)
    torch.testing.assert_close(
        probabilities,
        torch.tensor(result.main_generation.old_logprobs),
        atol=1e-5,
        rtol=0,
    )

    greedy = local.LocalModelClient(
        replace(settings, do_sample=False), model=model, tokenizer=wrapped
    )
    result = greedy.generate(Role.MAIN, messages, [ToolName.SUBMIT], run, trace)
    assert result.main_generation is not None
    with pytest.raises(ValueError, match="requires sampled logprobs"):
        main_logprobs(model, result.main_generation)
