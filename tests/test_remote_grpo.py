"""Two real GRPO updates over local process pipes. All model and task files are fixtures."""

from __future__ import annotations

import io
import json
import random
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest

from copatch_rl.contracts import GraderResult, RunConfig
from copatch_rl.execution.project import RepoWorkspace
from copatch_rl.models.project import LocalQwen
from copatch_rl.pipelines import HarnessEpisodeRunner
from copatch_rl.training.config import HarnessSettings
from copatch_rl.training.rollout import TrainingAdapter
from tests.test_project_agent import RoleScriptedModel, _make_repo_and_task

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
hf = pytest.importorskip("transformers")

from tokenizers import Tokenizer, models  # noqa: E402

from copatch_rl.models.remote_grpo import RemoteGRPOMain  # noqa: E402
from copatch_rl.training.checkpoint import load_checkpoint  # noqa: E402
from copatch_rl.training.grpo_adapter import grpo_step  # noqa: E402
from copatch_rl.training.grpo_server import ResidentGRPO, serve  # noqa: E402
from copatch_rl.training.model_setup import prepare_grpo_from_b3_lora  # noqa: E402
from tests.test_dual_lora_grpo import toy_b3 as toy_b3  # noqa: E402


def _dag_tokenizer(base):
    # Let a single *sampled* token decode to a small executable plan. Distinct IDs still
    # have real logits/gradients; the mock workers can exercise the actual Harness.
    dag = (
        "\n```yaml\nsteps:\n"
        "  - step: 1\n    agents: [{agent: coder, ref: []}]\n"
        "  - step: 2\n    agents: [{agent: tester, ref: [coder]}]\n```"
    )
    vocab = {"<unk>": 0, **{f"diagnosis: route {i}{dag}": i for i in range(1, 24)}}
    hf.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<unk>",
        chat_template="{{ messages[0]['content'] }} {{ messages[1]['content'] }}",
    ).save_pretrained(base)


def _sample_group(main, task, origin, workspaces, index):
    gen = random.Random(42 + index)
    seen_workers = []

    def make_runner(task, config, episode_id):
        correct = int(episode_id.split("-")[-2]) % 2 == 0
        edit = {
            "tool": "Edit",
            "path": "calc.py",
            "old_string": "a - b",
            "new_string": "a + b" if correct else "a * b + 1",
        }
        finish = {"tool": "finish", "report": "Done"}
        worker = RoleScriptedModel({"coder": [edit, finish], "tester": [finish]})
        seen_workers.append(worker)
        return HarnessEpisodeRunner(
            main_model=main,
            sub_model=worker,
            workspace_factory=lambda t, ep: RepoWorkspace(
                workspaces / ep, origin, t.base_commit, use_docker=False, sanitize=False
            ),
            run_id="loopback",
            harness=HarnessSettings(max_turns=1, main_max_tokens=1),
            grpo_generator=gen,
        )

    def grade(patch):
        common = dict(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            error_detail="SECRET_GRADER_STDERR_FIXTURE",
        )
        if patch.is_empty:
            return GraderResult(**common, status="EMPTY_PATCH")
        solved = "+    return a + b" in patch.patch_text
        return GraderResult(
            **common,
            status="GRADED",
            f2p_passed=int(solved),
            f2p_total=1,
            p2p_passed=1,
            p2p_total=1,
            resolved=solved,
        )

    group = TrainingAdapter(make_runner, grade).sample_group(
        task,
        RunConfig(experiment_group="b4", policy_version=main.state["policy_version"], seed=42),
        group_id=f"g{index:04d}",
    )
    assert group.complete and len(group.attempts) == len(group.trajectories) == 4
    assert any(worker.seen_prompts["coder"] for worker in seen_workers)
    assert {trace.episode.grade.resolved for trace in group.trajectories} == {False, True}
    for trace in group.trajectories:
        (turn,) = trace.main_generations
        assert len(turn.generated_ids) == len(turn.old_logprobs) == sum(turn.loss_mask) == 1
        assert turn.input_ids and turn.generation_params["temperature"] == 1.0
        assert turn.generation_params["policy_version"] == main.state["policy_version"]
        assert turn.generation_params["weights_digest"] == main.state["weights_digest"]
    return group


def test_pipe_roundtrip_update_restart_and_export(toy_b3, tmp_path, monkeypatch):
    settings, base, adapter = toy_b3
    _dag_tokenizer(base)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    origin, fixture = _make_repo_and_task(tmp_path)
    task = fixture.model_copy(update={"split": "train"})
    config = tmp_path / "toy.toml"
    config.write_text(
        '[model]\ndtype="float32"\nrank=2\nalpha=4\ntarget_modules=["v_proj"]\n'
        "[grpo]\nlearning_rate=0.05\ndev_eval_every_updates=1\n"
    )
    run = tmp_path / "resident"
    ckpt = run / "checkpoints" / "latest.pt"
    cmd = [
        sys.executable,
        "-m",
        "copatch_rl.training.grpo_server",
        "--config",
        str(config),
        "--device",
        "cpu",
        "--base-model",
        str(base),
        "--b3-lora",
        str(adapter),
        "--run-dir",
        str(run),
        "--run-id",
        "loopback",
    ]
    with RemoteGRPOMain(cmd) as main:
        before = main.state.copy()
        with pytest.raises(RuntimeError, match="zero_step"):
            main.sample_for_grpo("x", "y", turn=1, max_tokens=1, seed=42)
        gate = main.zero_step_verify()
        assert gate["max_abs_logprob_diff"] == gate["mean_kl"] == 0.0
        assert gate["reference_digest"] == before["reference_digest"]
        assert main.count_tokens("system", "fixture") > 0
        assert main.reply("system", "fixture", 1).output_tokens == 1
        with pytest.raises((RuntimeError, ValueError)):
            main.sample_for_grpo("x", "y", turn=1, max_tokens=1, temperature=0.5)
        sent = []
        rpc = main._request

        def capture(op, **kwargs):
            sent.append(json.dumps([op, kwargs]))
            return rpc(op, **kwargs)

        monkeypatch.setattr(main, "_request", capture)
        grp = _sample_group(main, task, origin, tmp_path / "ws", 0)
        first = grp.trajectories[0]
        (turn,) = first.main_generations
        bad = turn.model_copy(
            update={
                "generation_params": {
                    **turn.generation_params,
                    "weights_digest": "wrong-policy",
                }
            }
        )
        mixed = replace(
            grp,
            trajectories=(
                first.model_copy(update={"main_generations": (bad,)}),
                *grp.trajectories[1:],
            ),
        )
        with pytest.raises((RuntimeError, ValueError)):
            main.grpo_step(mixed, task.difficulty, settings.grpo)

        # Corrupt the last trace after the preceding episodes could already accumulate grads.
        last = grp.trajectories[-1]
        (turn,) = last.main_generations
        bad = turn.model_copy(update={"old_logprobs": (turn.old_logprobs[0] - 1,)})
        off_policy = replace(
            grp,
            trajectories=(
                *grp.trajectories[:-1],
                last.model_copy(update={"main_generations": (bad,)}),
            ),
        )
        with pytest.raises(RuntimeError, match="Old logprobs"):
            main.grpo_step(off_policy, task.difficulty, settings.grpo)
        assert torch.load(ckpt, weights_only=True)["progress"]["sampler_state"]["cursor"] == 0
        result = main.grpo_step(grp, task.difficulty, settings.grpo)
        assert "SECRET_" not in "\n".join(sent)
        op, request = json.loads(sent[-1])
        assert op == "grpo_step"
        assert len(request["group"]["attempts"]) == len(request["group"]["trajectories"]) == 4
        assert '"patch_text"' not in sent[-1] and '"error_detail"' not in sent[-1]
        assert result["updated"] and result["variance_kind"] == "code_score_diff"
        assert result["active_tokens"] == 4 and result["grad_norm"] > 0
        assert result["reference_digest"] == before["reference_digest"]
        assert result["weights_digest"] != before["weights_digest"]
        assert result["mean_kl"] == 0.0 and result["loss"] is not None
        assert ckpt.is_file()

    # Independent in-memory continuation from the first saved policy + AdamW moments.
    control, _, opt = prepare_grpo_from_b3_lora(settings, base, adapter)
    first_ckpt = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert load_checkpoint(ckpt, control, opt, identity=first_ckpt["identity"]).global_step == 1
    assert opt.state and all(int(s["step"]) == 1 for s in opt.state.values())

    with RemoteGRPOMain(cmd) as restarted:
        assert restarted.state["cursor"] == restarted.state["updates_completed"] == 1
        assert restarted.state["policy_version"] == result["policy_version"]
        assert restarted.state["weights_digest"] == result["weights_digest"]
        with pytest.raises((RuntimeError, ValueError)):
            restarted.grpo_step(grp, task.difficulty, settings.grpo)

        group2 = _sample_group(restarted, task, origin, tmp_path / "ws", 1)
        second = restarted.grpo_step(group2, task.difficulty, settings.grpo)
        assert second["updated"] and second["cursor"] == second["updates_completed"] == 2
        assert second["weights_digest"] != result["weights_digest"]
        assert second["reference_digest"] == before["reference_digest"]
        snapshot = restarted.export_snapshot("b4-fixture")["path"]

    expected = grpo_step(
        control,
        opt,
        group2,
        difficulty=task.difficulty,
        completion_budget=settings.grpo.completion_budget,
    )
    assert expected.updated and expected.reference_digest == second["reference_digest"]
    latest = torch.load(ckpt, map_location="cpu", weights_only=True)
    torch.testing.assert_close(opt.state_dict(), latest["optimizer"], atol=0, rtol=0)
    restored = LocalQwen(base, device="cpu", adapter_path=snapshot, dtype="float32")
    assert set(restored.model.peft_config) == {"default"}
    assert not (restored.adapter_path / "b3_ref").exists()
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3]])
        assert torch.equal(control.eval()(ids).logits, restored.model(ids).logits)


def test_formal_periodic_snapshot_recovers_checkpoint_before_export(toy_b3, tmp_path):
    settings, base, adapter = toy_b3
    run = tmp_path / "formal"
    run.mkdir()

    def resident():
        return ResidentGRPO(settings, base, adapter, run, "formal", "cpu", formal_120=True)

    worker = resident()
    worker.zero_step_verify()
    assert worker.state()["formal_120"] and not (run / "snapshots").exists()
    worker.updates, worker.cursor = 1, 2
    worker.last_result = {"updated": True}
    worker._save()  # simulate interruption between the durable update and scheduled export
    restored = resident()
    snap = run / "snapshots" / "update-0001"
    assert (snap / "adapter_model.safetensors").is_file() and not (snap / "b3_ref").exists()
    previous = (snap / "snapshot.json").read_bytes()
    assert json.loads(previous)["policy_version"] == restored.policy_version
    restored.cursor += 1
    restored.last_result = {"updated": False}
    restored._save()
    assert resident().updates == 1 and (snap / "snapshot.json").read_bytes() == previous


def test_formal_shutdown_requires_final_commit_and_survives_lost_ack(toy_b3, tmp_path, monkeypatch):
    settings, base, adapter = toy_b3
    run = tmp_path / "formal"
    run.mkdir()
    proc = Mock()
    monkeypatch.setattr("copatch_rl.training.grpo_server.subprocess.Popen", proc)
    worker = ResidentGRPO(settings, base, adapter, run, "formal", "cpu", formal_120=True)
    worker.zero_step_verify()
    worker.cursor = 120
    worker._save()
    req = {
        "op": "finish_and_shutdown",
        "policy_version": worker.policy_version,
        "weights_digest": worker.weights_digest,
    }
    with pytest.raises(ValueError, match="CUDA"):
        worker.dispatch(req)
    # Exercise the server's CUDA-only shutdown guard without opening a GPU.
    worker.device = torch.device("cuda")
    with pytest.raises(ValueError, match="Missing final artifact"):
        worker.dispatch(req)
    worker._export("final")
    with pytest.raises(ValueError, match="Stale"):
        worker.dispatch({**req, "weights_digest": "another-policy"})
    worker.formal_120 = False
    with pytest.raises(ValueError, match="formal CUDA"):
        worker.dispatch(req)
    worker.formal_120 = True
    serve(worker, io.StringIO(), io.StringIO())  # ordinary SSH EOF
    proc.assert_not_called()

    class LostAck(io.StringIO):
        def write(self, data):
            if "shutdown_requested" in data:
                raise BrokenPipeError
            return super().write(data)

    with pytest.raises(BrokenPipeError):
        serve(worker, io.StringIO(json.dumps(req) + "\n"), LostAck())
    assert proc.call_count == 1 and proc.call_args.args == (["/usr/bin/shutdown"],)
