from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from copatch_rl.contracts import MainGeneration

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from copatch_rl.training import model_setup, sft  # noqa: E402


def _tiny_qwen() -> torch.nn.Module:
    return transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(
            vocab_size=24,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


def test_supervision_keeps_only_the_current_main_decision() -> None:
    turn = MainGeneration(
        main_step=2,
        input_ids=(1, 14, 15, 16),
        generated_ids=(4, 5, 2),
        old_logprobs=(-3.0, -4.0, -0.2),
        loss_mask=(True, True, False),
        generation_params={},
    )

    assert sft.main_supervision(turn) == (
        (1, 14, 15, 16, 4, 5, 2),
        (-100, -100, -100, -100, 4, 5, -100),
    )
    assert sft.main_supervision(
        sft.SFTDecision(input_ids=(1, 20), generated_ids=(6,), loss_mask=(True,))
    ) == ((1, 20, 6), (-100, -100, 6))


@pytest.mark.parametrize(
    ("target", "mask", "message"),
    [
        ((4,), (False,), "no supervised Main tokens"),
        ((4, 5), (True,), "same length"),
        ((), (), "nonempty prefix and completion"),
    ],
)
def test_supervision_rejects_unusable_decisions(
    target: tuple[int, ...], mask: tuple[bool, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        sft.main_supervision(sft.SFTDecision((1,), target, mask))


def test_sft_recomputes_each_prefix_and_updates_only_main_lora() -> None:
    torch.manual_seed(17)
    base = _tiny_qwen()
    original = [(param, param.detach().clone()) for param in base.parameters()]
    model = model_setup.attach_main_lora(base, target_modules=("q_proj",), rank=2)
    adapter = model_setup.trainable_main_parameters(model)
    initial = [param.detach().clone() for param in adapter]
    sub = _tiny_qwen().requires_grad_(False)
    frozen_sub = [(param, param.detach().clone()) for param in sub.parameters()]
    optimizer = torch.optim.AdamW(adapter, lr=0.02)
    turns = [
        sft.SFTDecision((1, 14, 15), (4, 2), (True, False)),
        sft.SFTDecision((1, 20), (7, 8), (True, True)),
    ]

    with torch.no_grad():
        first = model(input_ids=torch.tensor([[1, 14, 15, 4, 2]])).logits
        second = model(input_ids=torch.tensor([[1, 20, 7, 8]])).logits
        expected = torch.nn.functional.cross_entropy(
            torch.stack([first[0, 2], second[0, 1], second[0, 2]]), torch.tensor([4, 7, 8])
        )

    assert sft.sft_step(model, optimizer, turns) == pytest.approx(float(expected))
    assert any(
        not torch.equal(param, before) for param, before in zip(adapter, initial, strict=True)
    )
    for param, before in original + frozen_sub:
        assert not param.requires_grad
        assert param.grad is None
        assert torch.equal(param, before)


def test_invalid_lora_target_and_optimizer_fail_explicitly() -> None:
    base = _tiny_qwen()
    with pytest.raises(ValueError, match="target module not found"):
        model_setup.attach_main_lora(base, target_modules=("q_proj", "unknown_projection"))
    assert all(param.requires_grad for param in base.parameters())

    model = model_setup.attach_main_lora(base, target_modules=("q_proj",), rank=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="exactly the trainable Main LoRA"):
        sft.sft_step(model, optimizer, [sft.SFTDecision((1,), (4,), (True,))])


def test_verified_loader_uses_only_local_model_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "assets.toml"
    asset_path = tmp_path / "model"
    verify = Mock(
        return_value=SimpleNamespace(
            assets={"main_qwen": SimpleNamespace(path=asset_path)},
            role_assets={"main": "main_qwen"},
        )
    )
    config = SimpleNamespace(model_type="qwen2")
    tokenizer = SimpleNamespace(chat_template="fixture template")
    load_config = Mock(return_value=config)
    load_tokenizer = Mock(return_value=tokenizer)
    load_model = Mock(return_value=_tiny_qwen())
    monkeypatch.setattr(model_setup, "verify_assets", verify)
    monkeypatch.setattr(model_setup.AutoConfig, "from_pretrained", load_config)
    monkeypatch.setattr(model_setup.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(model_setup.AutoModelForCausalLM, "from_pretrained", load_model)

    model, returned_tokenizer = model_setup.load_verified_main(
        config_path, assets_root=tmp_path, target_modules=("q_proj",), rank=2
    )

    verify.assert_called_once_with(config_path, root=tmp_path, asset_ids=("main_qwen",))
    options = {"local_files_only": True, "trust_remote_code": False}
    load_config.assert_called_once_with(asset_path, **options)
    load_tokenizer.assert_called_once_with(asset_path, **options)
    load_model.assert_called_once_with(
        asset_path, config=config, dtype="auto", use_safetensors=True, **options
    )
    assert returned_tokenizer is tokenizer
    assert model_setup.trainable_main_parameters(model)
