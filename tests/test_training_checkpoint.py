import random
from pathlib import Path
from typing import Any, BinaryIO

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from copatch_rl.training.checkpoint import (  # noqa: E402
    CheckpointError,
    CheckpointState,
    load_checkpoint,
    load_main_adapter,
    save_checkpoint,
)
from copatch_rl.training.model_setup import (  # noqa: E402
    attach_main_lora,
    trainable_main_parameters,
)

IDENTITY = {"base_model": "mock/b3_merged", "base_revision": "r1", "tokenizer_hash": "tiny-fixture"}


def tiny_main(rank: int = 2, seed: int = 347) -> peft.PeftModel:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        base = transformers.Qwen3ForCausalLM(
            transformers.Qwen3Config(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=32,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            )
        )
        return attach_main_lora(base, target_modules=("q_proj",), rank=rank)


def update(
    model: peft.PeftModel,
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.StepLR,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    inputs = torch.randint(3, 24, (2, 4))
    loss = model(input_ids=inputs, labels=inputs).loss * random.uniform(0.1, 0.9)
    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.detach()


def test_resume_reproduces_next_update(tmp_path: Path) -> None:
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state()
    try:
        random.seed(11)
        torch.random.default_generator.manual_seed(13)
        model = tiny_main()
        adapter = trainable_main_parameters(model)
        optimizer = torch.optim.AdamW(adapter, lr=0.04)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        update(model, optimizer, scheduler)

        path = tmp_path / "run" / "step-1.pt"
        state = CheckpointState(global_step=1, sampler_state={"cursor": 4, "group": ["t1"]})
        save_checkpoint(path, model, optimizer, identity=IDENTITY, state=state, scheduler=scheduler)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert set(payload["adapter"]) == {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        assert len(payload["adapter"]) == 2
        assert (
            isinstance(payload["reference_digest"], str) and len(payload["reference_digest"]) == 64
        )

        expected_loss = update(model, optimizer, scheduler)
        expected_rate = scheduler.get_last_lr()

        random.random()
        torch.rand(5)
        restored = tiny_main()
        restored_optimizer = torch.optim.AdamW(trainable_main_parameters(restored), lr=0.2)
        restored_scheduler = torch.optim.lr_scheduler.StepLR(
            restored_optimizer, step_size=1, gamma=0.5
        )
        assert (
            load_checkpoint(
                path,
                restored,
                restored_optimizer,
                identity=IDENTITY,
                scheduler=restored_scheduler,
            )
            == state
        )
        actual_loss = update(restored, restored_optimizer, restored_scheduler)
        assert torch.equal(actual_loss, expected_loss)
        assert restored_scheduler.get_last_lr() == expected_rate
        for actual, expected in zip(restored.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        random.setstate(python_rng)
        torch.set_rng_state(torch_rng)


def test_resume_rejects_wrong_identity_reference_digest_shape_and_optimizer_order(
    tmp_path: Path,
) -> None:
    source = tiny_main()
    parameters = trainable_main_parameters(source)
    optimizer = torch.optim.AdamW(parameters)
    path = tmp_path / "checkpoint.pt"
    state = CheckpointState(global_step=0, sampler_state={})
    save_checkpoint(path, source, optimizer, identity=IDENTITY, state=state)

    different_identity = {**IDENTITY, "base_revision": "r2"}
    with pytest.raises(CheckpointError, match="identity"):
        load_checkpoint(path, source, optimizer, identity=different_identity)

    different_base = tiny_main(seed=999)
    diff_base_opt = torch.optim.AdamW(trainable_main_parameters(different_base))
    with pytest.raises(CheckpointError, match="reference base weights"):
        load_checkpoint(path, different_base, diff_base_opt, identity=IDENTITY)

    other_rank = tiny_main(rank=1)
    other_optimizer = torch.optim.AdamW(trainable_main_parameters(other_rank))
    with pytest.raises(CheckpointError, match="geometry"):
        load_checkpoint(path, other_rank, other_optimizer, identity=IDENTITY)

    reordered = torch.optim.AdamW(reversed(parameters))
    with pytest.raises(CheckpointError, match="parameter order"):
        load_checkpoint(path, source, reordered, identity=IDENTITY)
    assert not other_optimizer.state
    assert not reordered.state


def test_failed_save_keeps_previous_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tiny_main()
    optimizer = torch.optim.AdamW(trainable_main_parameters(model))
    path = tmp_path / "checkpoint.pt"
    state = CheckpointState(global_step=0, sampler_state={})
    save_checkpoint(path, model, optimizer, identity=IDENTITY, state=state)
    original = path.read_bytes()

    def interrupted_save(payload: object, output: BinaryIO) -> None:
        output.write(b"interrupted")
        raise OSError("simulated write failure")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(CheckpointError, match="could not save"):
        save_checkpoint(path, model, optimizer, identity=IDENTITY, state=state)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_failed_load_restores_optimizer_and_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tiny_main()
    parameters = trainable_main_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=0.03)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    path = tmp_path / "checkpoint.pt"
    state = CheckpointState(global_step=0, sampler_state={})
    save_checkpoint(path, model, optimizer, identity=IDENTITY, state=state, scheduler=scheduler)

    optimizer.param_groups[0]["lr"] = 0.01
    scheduler.last_epoch = 4
    original_load = type(scheduler).load_state_dict

    def interrupted_load(
        active_scheduler: torch.optim.lr_scheduler.StepLR, state_dict: dict[str, Any]
    ) -> None:
        original_load(active_scheduler, state_dict)
        if active_scheduler.last_epoch == 0:
            raise RuntimeError("simulated scheduler restore failure")

    monkeypatch.setattr(type(scheduler), "load_state_dict", interrupted_load)
    with pytest.raises(CheckpointError, match="could not restore"):
        load_checkpoint(path, model, optimizer, identity=IDENTITY, scheduler=scheduler)

    assert optimizer.param_groups[0]["lr"] == 0.01
    assert scheduler.last_epoch == 4


def test_load_main_adapter_restores_lora_with_fresh_optimizer(tmp_path: Path) -> None:
    source = tiny_main()
    optimizer = torch.optim.AdamW(trainable_main_parameters(source), lr=0.04)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    update(source, optimizer, scheduler)
    path = tmp_path / "grpo_adapter.pt"
    save_checkpoint(
        path,
        source,
        optimizer,
        identity=IDENTITY,
        scheduler=scheduler,
        state=CheckpointState(global_step=1, sampler_state={}),
    )

    target = tiny_main()
    grpo_optimizer = torch.optim.AdamW(trainable_main_parameters(target), lr=0.005)
    load_main_adapter(path, target, identity=IDENTITY)
    for actual, expected in zip(target.parameters(), source.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not grpo_optimizer.state
    assert grpo_optimizer.param_groups[0]["lr"] == 0.005
