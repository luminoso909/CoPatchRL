"""Offline small random models: these checks are not Qwen capability evidence."""

import json
from dataclasses import replace

import pytest

from copatch_rl.contracts import ErrorCode, Message, Role, RunConfig, ToolName, TraceContext
from copatch_rl.models import LocalConfig, LocalModelClient, ModelCallError
from copatch_rl.models.local_qwen import behavior_logprobs

torch = pytest.importorskip("torch", reason="Optional local model test dependencies are absent")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")
torch.set_num_threads(1)

RUN = RunConfig(mode="local", policy_version="random-policy", seed=7)
TRACE = TraceContext(episode_id="e", session_id="s", main_step=2, policy_version="random-policy")
MAIN = LocalConfig(
    model_id="tiny-random-fixture",
    revision="random-seed-1",
    role_group="main",
    max_new_tokens=4,
    max_context_tokens=512,
    do_sample=True,
    temperature=0.7,
    top_p=0.8,
)


@pytest.fixture
def tiny_model():
    torch.manual_seed(1)
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=16,
            n_positions=512,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=None,
            eos_token_id=None,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
    )
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {
                "[UNK]": 0,
                **{
                    word: index
                    for index, word in enumerate(
                        [
                            "system",
                            "user",
                            "assistant",
                            "public",
                            "task",
                            "one",
                            "two",
                            "plan",
                            "code",
                            "review",
                            "hello",
                            "world",
                            "x",
                            "y",
                            "z",
                        ],
                        1,
                    )
                },
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} "
        "{% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
    )
    return model, tokenizer


def test_real_random_model_prefix_and_behavior_probabilities_align(tiny_model):
    model, tokenizer = tiny_model
    model.train()
    client = LocalModelClient(MAIN, model=model, tokenizer=tokenizer)
    messages = [Message(role="user", content="public task")]
    result = client.generate(Role.MAIN, messages, [ToolName.SUBMIT], RUN, TRACE)
    sample = result.main_generation
    assert sample is not None
    assert len(sample.generated_ids) == result.usage.output_tokens == 4
    assert len(sample.input_ids) == result.usage.input_tokens
    assert sample.loss_mask == (True, True, True, True)
    assert sample.main_step == TRACE.main_step
    assert sample.generation_params["logprob_convention"] == "behavior_temperature_top_p"
    assert sample.generation_params["grpo_eligible"] is True
    assert model.training is True
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(not parameter.requires_grad for parameter in model.parameters())
    # Recompute each exact real prefix with the random model, not fixture probabilities.
    model.eval()
    with torch.no_grad():
        for index, token in enumerate(sample.generated_ids):
            prefix = sample.input_ids + sample.generated_ids[:index]
            ids = torch.tensor([prefix])
            logits = model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
            ).logits
            expected = behavior_logprobs(logits[0, -1], MAIN.temperature, MAIN.top_p)[token]
            assert sample.old_logprobs[index] == pytest.approx(expected.item(), abs=1e-6)
    # Random gibberish still carries the truthful generation record for invalid-action accounting.
    assert result.action is None
    assert result.raw_tool_call == result.text
    repeated = client.generate(Role.MAIN, messages, [ToolName.SUBMIT], RUN, TRACE)
    assert repeated.main_generation.generated_ids == sample.generated_ids


def test_nucleus_cutoff_keeps_boundary_and_distribution_normalizes():
    logits = torch.log(torch.tensor([0.6, 0.3, 0.1]))
    probs = behavior_logprobs(logits, 1.0, 0.7).exp()
    assert probs.tolist() == pytest.approx([2 / 3, 1 / 3, 0], abs=1e-6)
    assert behavior_logprobs(logits, 1.0, 0.5).exp().tolist() == [1, 0, 0]
    with pytest.raises(ModelCallError):
        behavior_logprobs(torch.tensor([float("nan"), 1]), 1, 1)


def test_greedy_is_explicitly_not_a_grpo_distribution(tiny_model):
    model, tokenizer = tiny_model
    client = LocalModelClient(replace(MAIN, do_sample=False), model=model, tokenizer=tokenizer)
    response = client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert response.main_generation.old_logprobs == (0.0,) * 4
    assert response.main_generation.generation_params["grpo_eligible"] is False


def test_frozen_sub_excluded_from_optimizer_and_no_kv_cross_calls(tiny_model):
    model, tokenizer = tiny_model
    client = LocalModelClient(
        replace(MAIN, role_group="sub", do_sample=False), model=model, tokenizer=tokenizer
    )
    assert all(not parameter.requires_grad for parameter in model.parameters())
    unrelated = torch.nn.Parameter(torch.ones(1))
    client.assert_optimizer_excludes(torch.optim.SGD([unrelated], lr=0.1))
    with pytest.raises(ModelCallError) as error:
        client.assert_optimizer_excludes(torch.optim.SGD(model.parameters(), lr=0.1))
    assert error.value.code == ErrorCode.PERMISSION_DENIED
    captured = []

    def hook(module, args, kwargs):
        captured.append({key: value for key, value in kwargs.items() if key != "attention_mask"})

    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    first = client.generate(
        Role.PLANNER, [Message(role="user", content="plan one")], [], RUN, TRACE
    )
    second = client.generate(Role.CODER, [Message(role="user", content="code two")], [], RUN, TRACE)
    handle.remove()
    assert first.main_generation is second.main_generation is None
    assert first.action is second.action is None
    assert all(call["use_cache"] is False and "past_key_values" not in call for call in captured)
    second_prefix = captured[4]["input_ids"][0].tolist()
    text = tokenizer.decode(second_prefix)
    assert "code two" in text and "plan one" not in text
    next(model.parameters()).requires_grad_(True)
    with pytest.raises(ModelCallError):
        client.generate(Role.REVIEWER, [], [], RUN, TRACE)


def test_role_group_and_context_budget(tiny_model):
    model, tokenizer = tiny_model
    client = LocalModelClient(replace(MAIN, max_context_tokens=2), model=model, tokenizer=tokenizer)
    with pytest.raises(ModelCallError) as error:
        client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert error.value.code == ErrorCode.BUDGET_EXHAUSTED
    with pytest.raises(ModelCallError) as wrong_role:
        client.generate(Role.CODER, [], [], RUN, TRACE)
    assert wrong_role.value.code == ErrorCode.PERMISSION_DENIED


def test_generate_limited_caps_actual_tokens(tiny_model):
    model, tokenizer = tiny_model
    result = LocalModelClient(MAIN, model=model, tokenizer=tokenizer).generate_limited(
        Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE, max_output_tokens=2, timeout=3
    )
    assert result.usage.output_tokens == 2
    assert len(result.main_generation.generated_ids) == 2


def test_local_deadline_restores_model_mode(tiny_model):
    model, tokenizer = tiny_model
    now = [0.0]

    def advance(module, args, output):
        now[0] = 10.0

    handle = model.register_forward_hook(advance)
    client = LocalModelClient(MAIN, model=model, tokenizer=tokenizer, clock=lambda: now[0])
    with pytest.raises(ModelCallError) as error:
        client.generate_limited(
            Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE, max_output_tokens=4, timeout=1
        )
    handle.remove()
    assert error.value.code == ErrorCode.TIMEOUT
    assert model.training is True
    metadata = client.metadata_for(TRACE)
    assert metadata["usage_unknown"] is True
    assert metadata["error_code"] == "TIMEOUT"
    assert metadata["output_tokens_observed"] == 1
    assert metadata["input_tokens"] > 0


def test_load_existing_local_random_assets_without_network(tiny_model, tmp_path, monkeypatch):
    model, tokenizer = tiny_model
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = LocalModelClient(replace(MAIN, model_path=tmp_path))
    result = client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert result.usage.output_tokens == 4
    assert client.model is not None
    assert result.model_revision == MAIN.revision


def test_missing_path_never_triggers_model_download(tmp_path):
    client = LocalModelClient(replace(MAIN, model_path=tmp_path / "does-not-exist"))
    with pytest.raises(ModelCallError) as error:
        client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert "local model directory" in str(error.value)


def test_local_lora_reload_and_frozen_sub_adapter_rejection(tiny_model, tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    model, tokenizer = tiny_model
    base = tmp_path / "base"
    adapter = tmp_path / "adapter"
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM")
    )
    wrapped.save_pretrained(adapter)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = LocalModelClient(replace(MAIN, model_path=base, adapter_path=adapter))
    assert client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE).main_generation is not None
    with pytest.raises(ValueError):
        replace(MAIN, role_group="sub", adapter_path=adapter)
    with pytest.raises(ModelCallError):
        LocalModelClient(replace(MAIN, role_group="sub"), model=wrapped, tokenizer=tokenizer)


def test_single_coder_can_emit_actions_without_main_training_segment(tiny_model):
    model, tokenizer = tiny_model
    original_decode = tokenizer.decode
    tokenizer.decode = lambda *args, **kwargs: json.dumps(
        {"tool_name": "submit", "arguments": {"reason": "single coder done"}, "main_step": 999}
    )
    client = LocalModelClient(replace(MAIN, role_group="sub"), model=model, tokenizer=tokenizer)
    response = client.generate(Role.CODER, [], [ToolName.SUBMIT], RUN, TRACE)
    tokenizer.decode = original_decode
    assert response.action.main_step == TRACE.main_step
    assert response.main_generation is None


def test_injected_main_lora_retains_training_flags_and_updates_only_adapter(tiny_model):
    peft = pytest.importorskip("peft")
    model, tokenizer = tiny_model
    wrapped = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["c_attn"],
            task_type="CAUSAL_LM",
            fan_in_fan_out=True,
        ),
    )
    # A can intentionally freeze some adapter parameters; the client must not unfreeze them.
    next(
        parameter for name, parameter in wrapped.named_parameters() if "lora_A" in name
    ).requires_grad_(False)
    flags_before = {
        name: parameter.requires_grad
        for name, parameter in wrapped.named_parameters()
        if "lora_" in name
    }
    # Simulate an accidental trainable base weight in the supplied model.
    base_name, base_parameter = next(
        (name, parameter) for name, parameter in wrapped.named_parameters() if "lora_" not in name
    )
    base_parameter.requires_grad_(True)
    client = LocalModelClient(MAIN, model=wrapped, tokenizer=tokenizer)
    flags_after = {
        name: parameter.requires_grad
        for name, parameter in wrapped.named_parameters()
        if "lora_" in name
    }
    assert flags_after == flags_before
    assert all(not p.requires_grad for name, p in wrapped.named_parameters() if "lora_" not in name)
    base_before = base_parameter.detach().clone()
    trainable = [p for p in wrapped.parameters() if p.requires_grad]
    adapter_before = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.SGD(trainable, lr=0.1)
    wrapped.train()
    ids = torch.tensor([[1, 2, 3, 4]])
    wrapped(input_ids=ids, labels=ids).loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
    assert all(p.grad is None for name, p in wrapped.named_parameters() if "lora_" not in name)
    optimizer.step()
    assert torch.equal(base_before, base_parameter), base_name
    assert any(not torch.equal(before, after) for before, after in zip(adapter_before, trainable))
    client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert flags_after == {
        name: parameter.requires_grad
        for name, parameter in wrapped.named_parameters()
        if "lora_" in name
    }


def test_main_base_cannot_be_unfrozen_after_client_creation(tiny_model):
    model, tokenizer = tiny_model
    client = LocalModelClient(MAIN, model=model, tokenizer=tokenizer)
    assert not any(parameter.requires_grad for parameter in model.parameters())
    next(model.parameters()).requires_grad_(True)
    with pytest.raises(ModelCallError) as error:
        client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert error.value.code == ErrorCode.PERMISSION_DENIED
