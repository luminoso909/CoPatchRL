"""Training-loop checks use real tiny random Qwen/LoRA tensors, never downloaded assets."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from copatch_rl.contracts import (  # noqa: E402
    EpisodeRecord,
    ErrorCode,
    GraderResult,
    MainGeneration,
    RunConfig,
    TaskSpec,
    Trajectory,
)
from copatch_rl.training import runner  # noqa: E402
from copatch_rl.training.config import TrainingSettings  # noqa: E402
from copatch_rl.training.model_setup import attach_main_lora, trainable_main_parameters  # noqa: E402
from copatch_rl.training.rollout import TrainingAdapter  # noqa: E402
from copatch_rl.training.sft import SFTDecision  # noqa: E402


def _settings():
    return TrainingSettings.model_validate(
        {
            "model": {"target_modules": ["q_proj", "v_proj"], "rank": 2, "dropout": 0.1},
            "sft": {"learning_rate": 0.02},
            "grpo": {},
        }
    )


def _run(path, **updates):
    path.mkdir(parents=True, exist_ok=True)
    return runner.RunSettings(
        run_id="fixture",
        assets_config=path / "assets.toml",
        input_manifest=path / "data.json",
        output_dir=path,
        max_steps=3,
        batch_size=2,
        **updates,
    )


def _prepare(monkeypatch):
    models = []
    bases = []

    def prepare(settings, stage, assets, **kwargs):
        base = transformers.Qwen2ForCausalLM(
            transformers.Qwen2Config(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=32,
            )
        )
        before = {name: parameter.detach().clone() for name, parameter in base.named_parameters()}
        model = attach_main_lora(
            base,
            target_modules=settings.model.target_modules,
            rank=settings.model.rank,
            dropout=settings.model.dropout,
        )
        models.append(model)
        bases.append(before)
        learning_rate = (
            settings.sft.learning_rate if stage == "sft" else settings.grpo.learning_rate
        )
        return (
            model,
            object(),
            torch.optim.AdamW(trainable_main_parameters(model), lr=learning_rate),
        )

    monkeypatch.setattr(runner, "prepare_training", prepare)
    return models, bases


DECISIONS = [
    SFTDecision((1, 2), (4, 5), (True, False)),
    SFTDecision((1, 3), (6,), (True,)),
    SFTDecision((1, 8), (9, 10), (True, True)),
]
IDENTITY = {
    "stage": "sft",
    "config_sha256": "fixture-config",
    "base_model": "fixture/tiny",
    "base_revision": "r1",
    "base_sha256": "a" * 64,
    "lora_sha256": "b" * 64,
}


def test_sft_run_resumes_exact_update_and_preserves_interrupted_evidence(tmp_path, monkeypatch):
    models, bases = _prepare(monkeypatch)
    settings = _settings()
    reference = _run(tmp_path / "reference")
    expected = runner._execute(reference, settings, IDENTITY, "synthetic", DECISIONS, [], False)
    expected_model = models[-1]
    resumed = _run(tmp_path / "resumed")
    real_step = runner.sft_step
    calls = 0

    def interrupt(model, optimizer, decisions):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt("fixture interruption before the third update")
        return real_step(model, optimizer, decisions)

    monkeypatch.setattr(runner, "sft_step", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner._execute(resumed, settings, IDENTITY, "synthetic", DECISIONS, [], False)
    payload = torch.load(resumed.output_dir / "checkpoint.pt", weights_only=True)
    assert payload["progress"]["global_step"] == 2
    journal = resumed.output_dir / "training.jsonl"
    with journal.open("ab") as stream:
        stream.write(b'{"interrupted_partial')
    monkeypatch.setattr(runner, "sft_step", real_step)
    actual = runner._execute(resumed, settings, IDENTITY, "synthetic", DECISIONS, [], True)
    assert actual["completed_steps"] == expected["completed_steps"] == 3
    assert actual["optimizer_updates"] == expected["optimizer_updates"] == 3
    assert actual["cursor"] == 6
    assert Path(actual["adapter"], "adapter_model.safetensors").is_file()
    lineage = runner.load_lineage(Path(actual["adapter"]))
    assert lineage.stage == "sft" and lineage.source_sft_adapter_sha256 is None
    assert lineage.checkpoint_sha256 == runner._digest(Path(actual["checkpoint"]))
    for left, right in zip(models[-1].parameters(), expected_model.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for name, parameter in models[-1].base_model.model.named_parameters():
        if not parameter.requires_grad:
            original_name = name.replace(".base_layer.", ".")
            torch.testing.assert_close(parameter, bases[-1][original_name], rtol=0, atol=0)
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert any(row["event"] == "attempt_interrupted" for row in records)
    assert [row["step"] for row in records if row["event"] == "checkpoint_committed"] == [0, 1, 2]
    assert len(list(resumed.output_dir.glob("training.partial-*.bin"))) == 1
    before = Path(actual["checkpoint"]).read_bytes()
    runner._execute(resumed, settings, IDENTITY, "synthetic", DECISIONS, [], True)
    assert Path(actual["checkpoint"]).read_bytes() == before


def test_existing_output_requires_resume_and_rejects_changed_identity(tmp_path, monkeypatch):
    _prepare(monkeypatch)
    run = _run(tmp_path)
    runner._execute(run, _settings(), IDENTITY, "synthetic", DECISIONS, [], False)
    with pytest.raises(FileExistsError, match="--resume"):
        runner._execute(run, _settings(), IDENTITY, "synthetic", DECISIONS, [], False)
    with pytest.raises(ValueError, match="identity changed"):
        runner._execute(
            run,
            _settings(),
            {**IDENTITY, "config_sha256": "changed"},
            "synthetic",
            DECISIONS,
            [],
            True,
        )


def test_run_lock_excludes_a_second_writer(tmp_path):
    with runner._run_lock(tmp_path / "lock"):
        with pytest.raises(OSError):
            with runner._run_lock(tmp_path / "lock"):
                pytest.fail("second trainer acquired an active run")


def _decision(**changes):
    return {
        "task_id": "task",
        "episode_id": "episode",
        "main_step": 0,
        "split": "train",
        "policy_version": "teacher-v1",
        "tokenizer_revision": "revision",
        "role": "main",
        "input_ids": [1, 2],
        "generated_ids": [3, 4],
        "loss_mask": [True, False],
        "teacher_model_id": "fixture/main",
        "teacher_revision": "teacher-1",
        "event_file": "events.jsonl",
        "event_sha256": "a" * 64,
        "event_id": "decision-0",
        "acceptance": "accepted",
        "acceptance_reason": "handwritten test",
        "provenance": "synthetic",
        **changes,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "test"},
        {"role": "coder"},
        {"input_ids": [True]},
        {"loss_mask": [1, 0]},
        {"loss_mask": [False, False]},
        {"tokenizer_revision": "wrong"},
        {"acceptance": "rejected"},
    ],
)
def test_sft_input_rejects_wrong_split_role_tokens_masks_or_identity(tmp_path, changes):
    with pytest.raises(ValueError):
        runner._sft_rows([(tmp_path, _decision(**changes))], "revision")


def test_sft_input_rejects_duplicate_decisions_and_mixed_episode_policies(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        runner._sft_rows([(tmp_path, _decision()), (tmp_path, _decision())], "revision")
    with pytest.raises(ValueError, match="mixes Teacher policies"):
        runner._sft_rows(
            [
                (tmp_path, _decision()),
                (tmp_path, _decision(main_step=1, policy_version="other")),
            ],
            "revision",
        )


def test_sft_retains_audit_rows_but_only_trains_accepted_decisions(tmp_path):
    rows = [(tmp_path, _decision()), (tmp_path, _decision(main_step=1, acceptance="rejected"))]
    assert len(runner._sft_rows(rows, "revision")) == 1
    assert len(rows) == 2 and rows[1][1]["acceptance"] == "rejected"
    with pytest.raises(ValueError, match="no accepted"):
        runner._sft_rows(rows[1:], "revision")


def test_shuffle_resume_cursor_is_deterministic_across_epochs():
    whole = runner._batch_indices(7, 23, 0, 41, True)
    assert whole == (
        runner._batch_indices(7, 11, 0, 41, True) + runner._batch_indices(7, 12, 11, 41, True)
    )
    assert set(whole[:7]) == set(range(7))
    assert whole[:7] != whole[7:14]
    assert runner._batch_indices(3, 5, 2, 0, False) == [2, 0, 1, 2, 0]


@pytest.mark.parametrize(
    "mode,updates", [("mixed", 2), ("zero", 0), ("infra", 0), ("resume-mixed", 2)]
)
def test_grpo_job_keeps_groups_failures_unknown_costs_and_fresh_sft_optimizer(
    tmp_path, monkeypatch, bootstrap_cases, mode, updates
):
    models, _ = _prepare(monkeypatch)
    settings = _settings()
    sft_identity = dict(IDENTITY)
    sft_run = _run(tmp_path / "sft")
    runner._execute(sft_run, settings, sft_identity, "synthetic", DECISIONS, [], False)
    source_adapter = [
        parameter.detach().clone() for parameter in trainable_main_parameters(models[-1])
    ]
    run = runner.RunSettings(
        run_id="grpo",
        assets_config=tmp_path / "assets.toml",
        input_manifest=tmp_path / "tasks.json",
        output_dir=tmp_path / mode,
        initial_checkpoint=sft_run.output_dir / "checkpoint.pt",
        max_steps=2,
        batch_size=1,
    )
    run.output_dir.mkdir()
    task = TaskSpec.model_validate(bootstrap_cases["task"])
    task = task.model_copy(update={"split": "train"})
    row = runner.TaskRow(
        task_id=task.task_id,
        task=tmp_path / "task.json",
        task_sha256="a" * 64,
        runtime=tmp_path / "runtime.toml",
        grader=tmp_path / "grader.json",
    )
    calls = []
    policy_versions = []

    def build(*args, model, **kwargs):
        calls.append(model)
        for actual, expected in zip(trainable_main_parameters(model), source_adapter, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        stored = {}

        class Episode:
            def run_episode(self, task, config, *, episode_id, group_id):
                policy_versions.append(config.policy_version)
                record = EpisodeRecord(
                    task_id=task.task_id,
                    run_id=episode_id,
                    episode_id=episode_id,
                    root_session_id=episode_id,
                    policy_version=config.policy_version,
                    group_id=group_id,
                    ended_by=ErrorCode.SUBMITTED,
                    final_snapshot_id=episode_id,
                    cost_usd=0.5 if int(episode_id.split("-")[-2]) % 2 == 0 else None,
                )
                token = 4 + int(episode_id.split("-")[-2])
                was_training = model.training
                model.eval()
                with torch.no_grad():
                    logits = model(input_ids=torch.tensor([[1, 2, token]])).logits[0, 1].float()
                    logprob = torch.log_softmax(logits, dim=-1)[token].item()
                model.train(was_training)
                generation = MainGeneration(
                    main_step=0,
                    input_ids=(1, 2),
                    generated_ids=(token,),
                    old_logprobs=(logprob,),
                    loss_mask=(True,),
                    generation_params={
                        "grpo_eligible": True,
                        "do_sample": True,
                        "logprob_convention": "behavior_temperature_top_p",
                        "temperature": 1.0,
                        "top_p": 1.0,
                    },
                )
                stored[episode_id] = Trajectory(
                    episode=record,
                    initial_snapshot=task.initial_snapshot,
                    env_seed=config.seed,
                    main_generations=(generation,),
                    observations=(),
                )
                return record

            def trajectory(self, episode_id, **kwargs):
                return stored[episode_id]

        def grade(snapshot, task_id):
            status = (
                "INFRA_ERROR"
                if mode == "infra"
                else (
                    "SUCCESS"
                    if mode in {"mixed", "resume-mixed"} and int(snapshot.split("-")[-2]) % 2
                    else "TEST_FAILED"
                )
            )
            return GraderResult(task_id=task_id, submitted_snapshot_id=snapshot, status=status)

        return (
            TrainingAdapter(lambda *_: Episode(), grade),
            task,
            RunConfig(mode="local", policy_version="configured", seed=1),
        )

    identity = {**sft_identity, "stage": "grpo"}
    if mode == "resume-mixed":
        sample_and_update = runner.sample_and_update

        def interrupt(*args, before_update, **kwargs):
            def persist_then_interrupt(group):
                before_update(group)
                raise KeyboardInterrupt("after sampling, before optimizer/checkpoint")

            return sample_and_update(*args, before_update=persist_then_interrupt, **kwargs)

        monkeypatch.setattr(runner, "sample_and_update", interrupt)
        with pytest.raises(KeyboardInterrupt):
            runner._execute(
                run, settings, identity, "synthetic", [], [row], False, build_task=build
            )
        monkeypatch.setattr(runner, "sample_and_update", sample_and_update)
    summary = runner._execute(
        run, settings, identity, "synthetic", [], [row], mode == "resume-mixed", build_task=build
    )
    assert summary["optimizer_updates"] == updates
    assert summary["completed_steps"] == 2
    lineage = runner.load_lineage(Path(summary["adapter"]))
    assert lineage.stage == "grpo"
    assert lineage.source_sft_adapter_sha256 == runner.asset_sha256(
        sft_run.output_dir / "adapter-step-3"
    )
    assert lineage.source_sft_checkpoint_sha256 == runner._digest(run.initial_checkpoint)
    count = 16 if mode == "infra" else 12 if mode == "resume-mixed" else 8
    assert summary["known_cost_usd"] == count / 4
    assert summary["unknown_cost_episodes"] == count / 2
    assert summary["observed_episodes"] == count
    assert summary["cost_usd"] is None
    assert summary["unresolved_sampling_attempts"] == 0
    assert len(calls) == (2 if mode == "resume-mixed" else 1)
    if mode == "resume-mixed":
        assert summary["committed_known_cost_usd"] == 2
        assert summary["committed_unknown_cost_episodes"] == 4
    assert set(policy_versions) == {"grpo-0", "grpo-1"}
    groups = [json.loads(path.read_text()) for path in (run.output_dir / "groups").glob("*.json")]
    assert len(groups) == (3 if mode == "resume-mixed" else 2)
    assert all(len(group["attempts"]) == (8 if mode == "infra" else 4) for group in groups)
    if mode in {"mixed", "resume-mixed"}:
        assert any(
            not torch.equal(actual, expected)
            for actual, expected in zip(
                trainable_main_parameters(models[-1]), source_adapter, strict=True
            )
        )
    else:
        for actual, expected in zip(
            trainable_main_parameters(models[-1]), source_adapter, strict=True
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    resumed = runner._execute(
        run,
        settings,
        identity,
        "synthetic",
        [],
        [row],
        True,
        build_task=lambda *a, **k: pytest.fail("completed job resampled"),
    )
    assert resumed["optimizer_updates"] == updates


def _local_fixture_job(tmp_path, bootstrap_cases):
    manifests = pytest.importorskip("copatch_rl.data.manifests")
    tokenizers = pytest.importorskip("tokenizers")
    model_dir = tmp_path / "assets" / "main"
    model_dir.mkdir(parents=True)
    # Qwen2 AutoTokenizer reconstructs its native byte BPE backend. A generic
    # WordLevel tokenizer is not a valid substitute for that production loader.
    vocab = {
        char: index
        for index, char in enumerate(sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet()))
    }
    vocab["<|endoftext|>"] = len(vocab)
    tokenizer = transformers.Qwen2Tokenizer(vocab=vocab, merges=[])
    submit_action = '{"tool_name":"submit","arguments":{"reason":"fixture submission"}}'
    tokenizer.add_tokens([tokenizers.AddedToken(submit_action, normalized=False, special=False)])
    tokenizer.chat_template = "{{ messages | tojson }}"
    tokenizer.save_pretrained(model_dir)
    model = transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16384,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    )
    model.save_pretrained(model_dir, safe_serialization=True)
    restored = transformers.AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    assert restored.encode("real nonempty prompt")
    assert restored.encode(submit_action) == [257]
    assert restored.decode([257], skip_special_tokens=True) == submit_action
    checksum = runner.asset_sha256(model_dir)
    # All files are freshly generated tiny test assets. The registry identity
    # exercises the 4B planning metadata validator; this is not a real 4B model.
    (tmp_path / "assets.toml").write_text(f'''
[assets.main_qwen]
logical_path = "main"
model_family = "Qwen"
parameter_target = "4B"
model_id = "Qwen/Qwen3-4B"
revision = "{"1" * 40}"
checksum = "{checksum}"
[assets.frozen_sub]
logical_path = "unused-sub"
model_id = "fixture/random-sub"
revision = "{"2" * 40}"
checksum = "{"0" * 64}"
[local.role_assets]
main = "main_qwen"
planner = "frozen_sub"
coder = "frozen_sub"
reviewer = "frozen_sub"
''')
    task = TaskSpec.model_validate(bootstrap_cases["task"]).model_copy(update={"split": "train"})
    (tmp_path / "tasks.jsonl").write_text(task.model_dump_json() + "\n")
    options = dict(
        source="handwritten",
        revision="fixture-v1",
        license_id="test-fixture",
        provenance="synthetic",
        split="train",
    )
    task_manifest = manifests.build_manifest(tmp_path, ("tasks.jsonl",), kind="task", **options)
    task_manifest_path = tmp_path / "tasks.manifest.json"
    task_manifest_path.write_text(task_manifest.model_dump_json())
    rows = [
        _decision(
            task_id=task.task_id,
            main_step=index,
            event_id=f"action-{index}",
            tokenizer_revision="1" * 40,
        )
        for index in range(3)
    ]
    events = [
        {
            "event_id": row["event_id"],
            "kind": "action",
            "episode_id": row["episode_id"],
            "payload": {
                "role": "main",
                "task_id": row["task_id"],
                "synthetic": True,
                "teacher_model_id": row["teacher_model_id"],
                "teacher_revision": row["teacher_revision"],
                "tokenizer_revision": row["tokenizer_revision"],
                "policy_version": row["policy_version"],
                "main_generation": {
                    key: row[key]
                    for key in ("main_step", "input_ids", "generated_ids", "loss_mask")
                },
            },
        }
        for row in rows
    ]
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    for row in rows:
        row["event_sha256"] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    (tmp_path / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    sft_manifest = manifests.build_manifest(
        tmp_path,
        ("decisions.jsonl",),
        kind="sft",
        task_manifest=manifests.FileReference(
            path=task_manifest_path.name, sha256=runner._digest(task_manifest_path)
        ),
        **options,
    )
    (tmp_path / "sft.manifest.json").write_text(sft_manifest.model_dump_json())
    config_path = tmp_path / "sft.toml"
    config_path.write_text("""
[model]
target_modules = ["q_proj", "v_proj"]
rank = 2
alpha = 4
[sft]
learning_rate = 0.02
[grpo]
group_size = 4
[run]
run_id = "tiny-local"
assets_config = "assets.toml"
assets_root = "assets"
input_manifest = "sft.manifest.json"
output_dir = "training"
max_steps = 2
batch_size = 2
allow_synthetic = true
""")
    return config_path


@pytest.mark.parametrize("mixed_reviews", [False, True])
def test_configured_sft_uses_verified_local_files_and_c_manifest(
    tmp_path, bootstrap_cases, mixed_reviews
):
    config = _local_fixture_job(tmp_path, bootstrap_cases)
    if mixed_reviews:
        path = tmp_path / "decisions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["acceptance"] = "rejected"
        rows[-1]["acceptance_reason"] = "test reviewer rejected this decision"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest_path = tmp_path / "sft.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][0]["sha256"] = runner._digest(path)
        manifest.update(accepted_decisions=2, rejected_decisions=1, valid_main_tokens=2)
        manifest_path.write_text(json.dumps(manifest))
    actual = runner.run_training(config, stage="sft")
    assert actual["completed_steps"] == actual["optimizer_updates"] == 2
    assert actual["provenance"] == "synthetic"
    assert actual["input_counts"]["decision_count"] == 3
    assert actual["input_counts"]["accepted_decisions"] == 3 - int(mixed_reviews)
    assert actual["input_counts"]["rejected_decisions"] == int(mixed_reviews)
    assert Path(actual["adapter"], "adapter_model.safetensors").is_file()
    assert runner.run_training(config, stage="sft", resume=True)["cursor"] == 4
    (tmp_path / "events.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="event hash mismatch"):
        runner.run_training(config, stage="sft", resume=True)


def test_configured_training_refuses_synthetic_without_optin(tmp_path, bootstrap_cases):
    config = _local_fixture_job(tmp_path, bootstrap_cases)
    config.write_text(
        config.read_text().replace("allow_synthetic = true", "allow_synthetic = false")
    )
    with pytest.raises(ValueError, match="synthetic"):
        runner.run_training(config, stage="sft")
    assert not (tmp_path / "training").exists()


@pytest.mark.parametrize("tamper", ["checkpoint", "weights", "config", "summary"])
def test_grpo_rejects_sft_export_not_matching_its_checkpoint(tmp_path, monkeypatch, tamper):
    from safetensors.torch import load_file, save_file

    _prepare(monkeypatch)
    source = _run(tmp_path / "sft")
    summary = runner._execute(source, _settings(), IDENTITY, "synthetic", DECISIONS, [], False)
    adapter = Path(summary["adapter"])
    lineage_path = adapter / "copatch_lineage.json"
    lineage = json.loads(lineage_path.read_text())
    if tamper == "checkpoint":
        checkpoint = Path(summary["checkpoint"])
        payload = torch.load(checkpoint, weights_only=True)
        next(iter(payload["adapter"].values())).add_(1)
        torch.save(payload, checkpoint)
    elif tamper == "weights":
        tensors = load_file(str(adapter / "adapter_model.safetensors"))
        next(iter(tensors.values())).add_(1)
        save_file(tensors, str(adapter / "adapter_model.safetensors"))
        lineage["adapter_weights_sha256"] = runner._digest(adapter / "adapter_model.safetensors")
    elif tamper == "config":
        path = adapter / "adapter_config.json"
        config = json.loads(path.read_text())
        config["lora_alpha"] += 1
        path.write_text(json.dumps(config))
        lineage["adapter_config_sha256"] = runner._digest(path)
    lineage_path.write_text(json.dumps(lineage))
    summary["adapter_sha256"] = "0" * 64 if tamper == "summary" else runner.asset_sha256(adapter)
    (source.output_dir / "summary.json").write_text(json.dumps(summary))
    run = _run(tmp_path / "grpo", initial_checkpoint=Path(summary["checkpoint"]))
    with pytest.raises(ValueError, match="SFT"):
        runner._execute(run, _settings(), {**IDENTITY, "stage": "grpo"}, "synthetic", [], [], False)
    assert not (run.output_dir / "checkpoint.pt").exists()


def test_lineage_rejects_changed_export_and_invalid_source(tmp_path, monkeypatch):
    _prepare(monkeypatch)
    source = _run(tmp_path / "sft")
    summary = runner._execute(source, _settings(), IDENTITY, "synthetic", DECISIONS, [], False)
    adapter = Path(summary["adapter"])
    lineage = runner.load_lineage(adapter)
    with pytest.raises(ValueError, match="SFT source"):
        runner.AdapterLineage.model_validate({**lineage.model_dump(), "stage": "grpo"})
    path = adapter / "adapter_config.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="contents differ"):
        runner.load_lineage(adapter)


@pytest.mark.skipif(os.environ.get("COPATCH_DOCKER_TESTS") != "1", reason="real Docker opt-in")
def test_configured_grpo_samples_four_tiny_episodes_and_verifies_saved_group(
    tmp_path, monkeypatch, bootstrap_cases
):
    """Synthetic task assets, actual tiny forward/sample/logprob and Docker grading.

    A fixed output-logit bias makes the random tiny policy emit the registered
    one-token submit action. This is mechanism evidence, never model capability.
    """
    manifests = pytest.importorskip("copatch_rl.data.manifests")
    pytest.importorskip("copatch_rl.app.training")
    from copatch_rl.harness.execution import source_hash

    image = os.environ.get("COPATCH_B_DOCKER_IMAGE")
    assert image and image.startswith("sha256:"), "requires an existing immutable local image"
    config = _local_fixture_job(tmp_path, bootstrap_cases)
    main_dir = tmp_path / "assets" / "main"
    assets_path = tmp_path / "assets.toml"
    assets = assets_path.read_text()
    checksum = runner.asset_sha256(main_dir)
    assets = assets.replace("0" * 64, checksum)
    assets_path.write_text(assets)
    shutil.copytree(main_dir, tmp_path / "assets" / "unused-sub")
    sft = runner.run_training(config, stage="sft")
    initial = tmp_path / "snapshot"
    initial.mkdir()
    code = b"def count_positive(values): return sum(value > 0 for value in values)\n"
    (initial / "solution.py").write_bytes(code)
    task = TaskSpec.model_validate(bootstrap_cases["task"]).model_copy(
        update={"split": "train", "initial_snapshot": source_hash({"solution.py": code})}
    )
    task_path = tmp_path / "task.json"
    task_path.write_text(task.model_dump_json())
    private = dict(
        schema_version=1,
        task_id=task.task_id,
        source_path="solution.py",
        function="count_positive",
        cases=[dict(args_json="[[0, 1, -1]]", expected_json="1")],
    )
    (tmp_path / "private.json").write_text(json.dumps(private))
    (tmp_path / "public.json").write_text(
        json.dumps(
            {
                "task_id": task.task_id,
                "suite_id": task.public_suite_id,
                "source_path": "solution.py",
                "function": "count_positive",
                "cases": [{"case_id": "public-0", "args_json": "[[1]]", "expected_json": "1"}],
            }
        )
    )
    (tmp_path / "runtime.toml").write_text(f'''
[run]
mode = "local"
policy_version = "configured"
seed = 42
[main]
model_id = "Qwen/Qwen3-4B"
revision = "{"1" * 40}"
model_path = "assets/main"
device = "cpu"
dtype = "float32"
max_new_tokens = 1
[sub]
model_id = "fixture/random-sub"
revision = "{"2" * 40}"
model_path = "assets/unused-sub"
[execution]
root = "workspaces"
initial_root = "{{task_dir}}/snapshot"
public_suite = "{{task_dir}}/public.json"
image = "{image}"
''')
    row = dict(
        task_id=task.task_id,
        task="task.json",
        task_sha256=runner._digest(task_path),
        runtime="runtime.toml",
        grader="private.json",
    )
    (tmp_path / "grpo-tasks.jsonl").write_text(json.dumps(row) + "\n")
    options = dict(
        source="local-random-tiny-handwritten-test",
        revision="fixture-v1",
        license_id="test-fixture",
        provenance="synthetic",
        split="train",
    )
    task_manifest = manifests.build_manifest(
        tmp_path, ("grpo-tasks.jsonl",), kind="task", **options
    )
    task_manifest_path = tmp_path / "grpo-tasks.manifest.json"
    task_manifest_path.write_text(task_manifest.model_dump_json())
    grpo_config = tmp_path / "grpo.toml"
    grpo_config.write_text(
        config.read_text()
        .replace('run_id = "tiny-local"', 'run_id = "tiny-grpo"')
        .replace(
            'input_manifest = "sft.manifest.json"', 'input_manifest = "grpo-tasks.manifest.json"'
        )
        .replace('output_dir = "training"', 'output_dir = "grpo"')
        .replace("max_steps = 2", "max_steps = 1")
        .replace("batch_size = 2", "batch_size = 1")
        + '\ninitial_checkpoint = "training/checkpoint.pt"\n'
    )
    prepare = runner.prepare_training

    def fixed_tiny_policy(*args, **kwargs):
        model, tokenizer, optimizer = prepare(*args, **kwargs)
        submit_id = tokenizer.convert_tokens_to_ids(
            '{"tool_name":"submit","arguments":{"reason":"fixture submission"}}'
        )

        def bias(_module, _inputs, logits):
            offset = torch.zeros_like(logits)
            offset[..., submit_id] = 1000
            return logits + offset

        model.get_output_embeddings().register_forward_hook(bias)
        return model, tokenizer, optimizer

    monkeypatch.setattr(runner, "prepare_training", fixed_tiny_policy)
    result = runner.run_training(grpo_config, stage="grpo")
    assert result["completed_steps"] == 1 and result["optimizer_updates"] == 0
    assert result["observed_episodes"] == 4
    lineage = runner.load_lineage(Path(result["adapter"]))
    assert lineage.source_sft_adapter_sha256 == sft["adapter_sha256"]
    groups = list((tmp_path / "grpo" / "groups").glob("*.json"))
    assert len(groups) == 1
    group = json.loads(groups[0].read_text())
    assert len(group["trajectories"]) == len(group["attempts"]) == 4
    wrappers = []
    for trace in group["trajectories"]:
        episode = trace["episode"]
        assert episode["reward"] == 1 and episode["grade"]["status"] == "SUCCESS"
        events = tmp_path / "grpo" / "episodes" / "traces" / f"{episode['episode_id']}.jsonl"
        wrappers.append(
            dict(
                trajectory=trace,
                provenance="synthetic",
                event_file=events.relative_to(tmp_path).as_posix(),
                event_sha256=runner._digest(events),
                host_record_file=groups[0].relative_to(tmp_path).as_posix(),
                host_record_sha256=runner._digest(groups[0]),
            )
        )
    (tmp_path / "grpo-records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in wrappers)
    )
    reference = manifests.FileReference(
        path=task_manifest_path.name, sha256=runner._digest(task_manifest_path)
    )
    saved = manifests.build_manifest(
        tmp_path,
        ("grpo-records.jsonl",),
        kind="grpo",
        task_manifest=reference,
        **options,
    )
    registration = tmp_path / "grpo-records.manifest.json"
    registration.write_text(saved.model_dump_json())
    assert manifests.verify_manifest(registration, allow_synthetic=True).trajectory_count == 4
    assert runner.run_training(grpo_config, stage="grpo", resume=True)["observed_episodes"] == 4
