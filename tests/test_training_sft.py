from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from copatch_rl.contracts import Difficulty, GraderResult, MainGeneration, Role, SFTSample
from copatch_rl.training.config import load_training_settings
from copatch_rl.training.sft import SFTDecision, filter_sft_samples, main_supervision

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from copatch_rl.training import model_setup, sft  # noqa: E402


def _tiny_qwen3() -> torch.nn.Module:
    return transformers.Qwen3ForCausalLM(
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


def _dag_yaml(nodes: int = 3) -> str:
    if nodes == 3:
        return (
            "diagnosis: simple\n```yaml\nsteps:\n"
            "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
            "  - step: 2\n    agents:\n      - agent: coder\n        ref: [searcher]\n"
            "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
        )
    return (
        "diagnosis: full\n```yaml\nsteps:\n"
        "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
        "  - step: 2\n    agents:\n      - agent: planner\n        ref: [searcher]\n"
        "      - agent: reviewer\n        ref: [searcher]\n"
        "  - step: 3\n    agents:\n      - agent: coder\n        ref: [planner, reviewer]\n"
        "  - step: 4\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
    )


def test_five_stage_sft_quality_sieve_filters_dedupes_and_samples_audit() -> None:
    real_grade = GraderResult(
        instance_id="repo__1",
        base_commit="abc",
        patch_sha256="h1",
        status="GRADED",
        f2p_passed=1,
        f2p_total=1,
        p2p_passed=1,
        p2p_total=1,
        resolved=True,
    )
    samples = [
        # 1. Valid real_run
        SFTSample(
            source="real_run",
            instance_id="repo__1",
            episode_id="r1",
            turn=1,
            visible_context="ctx-1",
            target_output=_dag_yaml(3),
            difficulty=Difficulty.EASY,
            score_status="graded",
            grade=real_grade,
        ),
        # 2. Duplicate synthetic for same (instance, turn, dag, ctx) -> dropped in favor of real_run
        SFTSample(
            source="synthetic",
            instance_id="repo__1",
            episode_id="s-dup",
            turn=1,
            visible_context="ctx-1",
            target_output=_dag_yaml(3),
            difficulty=Difficulty.EASY,
            score_status="not_executed",
            grade=None,
        ),
        # 3. Valid distinct synthetic sample
        SFTSample(
            source="synthetic",
            instance_id="repo__2",
            episode_id="s-ok",
            turn=1,
            visible_context="ctx-2",
            target_output=_dag_yaml(3),
            difficulty=Difficulty.EASY,
            score_status="not_executed",
            grade=None,
        ),
        # 4. Rejected at Stage 1 (YAML parse error)
        SFTSample(
            source="synthetic",
            instance_id="repo__3",
            episode_id="s-bad-yaml",
            turn=1,
            visible_context="ctx-3",
            target_output="no yaml here",
            difficulty=Difficulty.EASY,
            score_status="not_executed",
            grade=None,
        ),
        # 5. Rejected at Stage 2 (DAG rule error: Turn 1 prev.coder)
        SFTSample(
            source="synthetic",
            instance_id="repo__4",
            episode_id="s-bad-dag",
            turn=1,
            visible_context="ctx-4",
            target_output=(
                "diagnosis: bad\n```yaml\nsteps:\n"
                "  - step: 1\n    agents:\n      - agent: reviewer\n        ref: [prev.coder]\n"
                "  - step: 2\n    agents:\n      - agent: coder\n        ref: [reviewer]\n"
                "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
            ),
            prior_roles=(Role.CODER,),
            difficulty=Difficulty.EASY,
            score_status="not_executed",
            grade=None,
        ),
        # 6. Rejected at Stage 4 (Difficulty cap: 5 nodes on EASY N_max=3)
        SFTSample(
            source="synthetic",
            instance_id="repo__5",
            episode_id="s-overcap",
            turn=1,
            visible_context="ctx-5",
            target_output=_dag_yaml(5),
            difficulty=Difficulty.EASY,
            score_status="not_executed",
            grade=None,
        ),
    ]

    report = filter_sft_samples(samples, audit_ratio=0.10, audit_seed=42)
    assert len(report.kept) == 2
    assert report.real_run_count == 1
    assert report.synthetic_count == 1
    assert report.kept[0].episode_id == "r1"
    assert report.rejected_by_stage == {
        "yaml_parse": 1,
        "dag_rules": 1,
        "execution_gate": 0,
        "dedupe": 1,
        "difficulty_cap": 1,
    }
    assert len(report.audit_sample) == 1


def test_supervision_keeps_only_the_current_main_decision() -> None:
    turn = MainGeneration(
        turn=2,
        input_ids=(1, 14, 15, 16),
        generated_ids=(4, 5, 2),
        old_logprobs=(-3.0, -4.0, -0.2),
        loss_mask=(True, True, False),
        generation_params={},
    )

    assert main_supervision(turn) == (
        (1, 14, 15, 16, 4, 5, 2),
        (-100, -100, -100, -100, 4, 5, -100),
        1.0,
    )
    assert main_supervision(
        SFTDecision(input_ids=(1, 20), generated_ids=(6,), loss_mask=(True,), weight=2.0)
    ) == ((1, 20, 6), (-100, -100, 6), 2.0)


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
        main_supervision(SFTDecision((1,), target, mask))


def test_sft_updates_only_main_lora_and_exports_verified_dual_b3_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_training_settings(Path(__file__).resolve().parents[1] / "configs/training.toml")
    settings = settings.model_copy(
        update={"model": settings.model.model_copy(update={"dtype": "float32"})}
    )

    base_dir = tmp_path / "base_qwen3"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        _tiny_qwen3().save_pretrained(base_dir)

    fake_tokenizer = SimpleNamespace(chat_template="fixture", save_pretrained=Mock())
    monkeypatch.setattr(
        model_setup.AutoTokenizer, "from_pretrained", Mock(return_value=fake_tokenizer)
    )

    b3_model, tokenizer, sft_optimizer = model_setup.prepare_sft_training(settings, base_dir)
    base_digest_before = model_setup.reference_weights_digest(b3_model)

    # Run two SFT updates so LoRA B moves meaningfully away from 0
    decisions = [
        SFTDecision((1, 4, 5), (6, 7), (True, True), weight=1.0),
        SFTDecision((1, 8), (9, 10), (True, False), weight=1.0),
    ]
    loss1 = sft.sft_step(b3_model, sft_optimizer, decisions)
    loss2 = sft.sft_step(b3_model, sft_optimizer, decisions)
    assert loss1 > 0 and loss2 > 0
    assert model_setup.reference_weights_digest(b3_model) == base_digest_before

    # Export dual B3 artifacts: unmerged b3_sft_lora/ (Wave 3) + b3_merged/ (Wave 4 KL).
    artifacts = model_setup.export_b3_artifacts(b3_model, tokenizer, tmp_path / "wave2_b3")
    assert artifacts.sft_lora_dir.is_dir() and artifacts.merged_dir.is_dir()

    # Verify reload parity: b3_sft_lora(OFF) == untouched B2 AND b3_sft_lora(ON) == b3_merged!
    model_setup.verify_b3_dual_export(
        base_dir, artifacts, sample_input_ids=(1, 4, 5, 6), dtype=torch.float32, tolerance=1e-4
    )

    # Confirm B3 actually moved away from raw B2 so the toggle test is non-trivial
    raw_b2 = transformers.AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32).eval()
    merged_b3 = transformers.AutoModelForCausalLM.from_pretrained(
        artifacts.merged_dir, dtype=torch.float32
    ).eval()
    probe = torch.tensor([[1, 4, 5, 6]], dtype=torch.long)
    with torch.no_grad():
        assert not torch.allclose(raw_b2(input_ids=probe).logits, merged_b3(input_ids=probe).logits)
