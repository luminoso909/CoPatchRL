"""One real local inference action through the production Harness; no grading/update."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--docker-image", required=True, help="Existing immutable image ID")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--wall-seconds", type=int, default=600)
    parser.add_argument("--main-max-tokens", type=int, default=256)
    parser.add_argument("--sub-max-tokens", type=int, default=96)
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 600:
        parser.error("wall-seconds must be in 1..600 for this bounded probe")
    if not 1 <= args.main_max_tokens <= 256 or not 1 <= args.sub_max_tokens <= 96:
        parser.error("main-max-tokens must be in 1..256 and sub-max-tokens in 1..96")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    (args.output_dir / "executed_preflight_dispatch.py").write_bytes(source)
    started = time.monotonic()
    summary = {
        "schema_version": 1,
        "scope": "stage1_handwritten_protocol_dispatch_probe",
        "benchmark": False,
        "grading_performed": False,
        "optimizer_steps": 0,
        "grpo_supported": False,
        "script_sha256": hashlib.sha256(source).hexdigest(),
        "arguments": vars(args),
        "command": [sys.executable, *sys.argv],
        "checks": {},
    }
    runner = runtime = main_client = sub_client = None

    def progress(event: str, **data: object) -> None:
        row = {"event": event, "elapsed_seconds": time.monotonic() - started, **data}
        print(json.dumps(row, default=str, allow_nan=False), flush=True)
        with (args.output_dir / "probe_progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row, default=str, allow_nan=False) + "\n")

    try:
        import torch

        from copatch_rl.contracts import Budget, Role, RunConfig, TaskSpec, ToolName
        from copatch_rl.execution.public_tests import PublicCase, PublicSuite
        from copatch_rl.execution.sandbox import Limits
        from copatch_rl.harness.execution import CExecutionBackend
        from copatch_rl.harness.workflow import EpisodePaused, EpisodeRunner, Runtime
        from copatch_rl.models.local_qwen import LocalConfig, LocalModelClient

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is required; no fallback")
        torch.set_num_threads(4)
        manifests = {
            asset_id: json.loads((args.assets_root / "checksums" / f"{asset_id}.json").read_text())
            for asset_id in ("main_qwen", "frozen_sub")
        }
        main_asset, sub_asset = manifests["main_qwen"], manifests["frozen_sub"]
        main_client = LocalModelClient(
            LocalConfig(
                model_id=main_asset["model_id"],
                revision=main_asset["revision"],
                role_group="main",
                model_path=args.assets_root / main_asset["logical_path"],
                adapter_path=args.adapter_path,
                device="mps",
                dtype="bfloat16",
                max_new_tokens=args.main_max_tokens,
                max_context_tokens=4096,
                timeout=args.wall_seconds,
                do_sample=True,
                temperature=0.7,
                top_p=1.0,
            )
        )
        sub_client = LocalModelClient(
            LocalConfig(
                model_id=sub_asset["model_id"],
                revision=sub_asset["revision"],
                role_group="sub",
                model_path=args.assets_root / sub_asset["logical_path"],
                device="mps",
                dtype="bfloat16",
                max_new_tokens=args.sub_max_tokens,
                max_context_tokens=4096,
                timeout=args.wall_seconds,
                do_sample=False,
            )
        )
        # Load the actual adapters once, outside the episode's bounded action time.
        progress("models_loading")
        main_client._load()
        sub_client._load()
        summary["checks"]["independent_instances"] = main_client.model is not sub_client.model
        summary["checks"]["registered_asset_hashes"] = (
            main_client.identity["model_sha256"] == main_asset["sha256"]
            and sub_client.identity["model_sha256"] == sub_asset["sha256"]
        )
        summary["models"] = {
            "main": {"config": asdict(main_client.settings), "identity": main_client.identity},
            "shared_sub": {"config": asdict(sub_client.settings), "identity": sub_client.identity},
        }
        progress("models_loaded", mps_allocated_bytes=torch.mps.current_allocated_memory())
        initial = args.output_dir / "initial"
        initial.mkdir()
        (initial / "solution.py").write_text("def add(a, b):\n    return a + b\n")
        task_id, suite_id, episode_id = "dispatch-probe", "dispatch-public", "dispatch-probe-once"
        suite = PublicSuite(
            suite_id,
            task_id,
            "solution.py",
            "add",
            (
                PublicCase("positive", "[2, 3]", "5"),
                PublicCase("cancel", "[-2, 2]", "0"),
            ),
        )
        backend = CExecutionBackend.create(
            task_id=task_id,
            workspace_id="dispatch-workspace",
            root=args.output_dir / "workspaces",
            initial_root=initial,
            readable_files=("solution.py",),
            allowed_files=("solution.py",),
            suite_id=suite_id,
            suites={suite_id: suite},
            image=args.docker_image,
            limits=Limits(seconds=10, cpus=1, memory_mb=128, pids=32),
            synthetic=False,
        )
        task = TaskSpec(
            task_id=task_id,
            description=(
                "Hand-written protocol probe, not a benchmark. Implement add(a, b) for two "
                "integers in solution.py. Before coding, call_planner to request a concise "
                "implementation and public-test plan. Public examples: add(2, 3)=5 and "
                "add(-2, 2)=0. Do not claim execution or private-test success."
            ),
            entrypoint="add",
            allowed_files=("solution.py",),
            public_suite_id=suite_id,
            budget=Budget(
                max_main_steps=2,
                max_sub_calls=1,
                max_public_tests=1,
                max_code_revisions=1,
                max_generated_tokens=512,
                wall_time_seconds=args.wall_seconds,
            ),
            split="smoke",
            task_family="handwritten-protocol",
            difficulty="smoke",
            kind="function",
            source_revision="handwritten-protocol-v1",
            initial_snapshot=backend.initial_hash,
            private_suite_id="unused-no-private-grading",
        )
        run_config = RunConfig(
            mode="local", policy_version="stage1-inference-dispatch", seed=args.seed
        )
        runtime = Runtime(
            main_client,
            {role: sub_client for role in (Role.PLANNER, Role.CODER, Role.REVIEWER)},
            backend,
            args.output_dir / "runtime",
            workflow="dynamic",
            context_chars=12000,
            readable_files=("solution.py",),
        )
        runner = EpisodeRunner(runtime)
        write_json(args.output_dir / "task.json", task.model_dump(mode="json"))
        write_json(args.output_dir / "public_suite.json", asdict(suite))
        paused = False
        progress(
            "episode_started",
            pause_after_steps=1,
            registered_tools=[tool.value for tool in ToolName],
        )
        try:
            record = runner.run_episode(
                task, run_config, episode_id=episode_id, pause_after_steps=1
            )
            summary["terminal_record"] = record.model_dump(mode="json")
        except EpisodePaused:
            paused = True
        events = runner.events.read(episode_id)
        checkpoint = runner.checkpoints.load(episode_id)
        write_json(args.output_dir / "verified_checkpoint_state.json", checkpoint)
        requests = [e for e in events if e["kind"] == "model_request" and e["role"] == "main"]
        responses = [e for e in events if e["kind"] == "model_response" and e["role"] == "main"]
        sub_responses = [e for e in events if e["kind"] == "model_response" and e["role"] != "main"]
        actions = [e for e in events if e["kind"] == "action"]
        observations = [e for e in events if e["kind"] == "observation"]
        summary["checks"].update(
            {
                "main_request_all_tools": len(requests) == 1
                and set(requests[0]["tools"]) == {t.value for t in ToolName},
                "main_native_response": len(responses) == 1
                and bool(responses[0]["response"]["main_generation"]["generated_ids"])
                and responses[0]["response"]["model_revision"] == main_asset["revision"],
                "one_successful_dispatch": len(actions) == len(observations) == 1
                and observations[0]["observation"]["status"] == "ok"
                and observations[0]["action_id"] == actions[0]["event_id"],
                "checkpoint_committed": checkpoint["event_count"] == len(events)
                and checkpoint["budget"]["main_steps"] == 1
                and len(checkpoint["generations"]) == len(checkpoint["observations"]) == 1,
                "real_runtime": checkpoint["synthetic"] is False,
                "inference_only_parameters": all(
                    not p.requires_grad and p.grad is None
                    for client in (main_client, sub_client)
                    for p in client.model.parameters()
                ),
            }
        )
        summary["delegation_path_passed"] = bool(sub_responses) and all(
            event["response"]["model_revision"] == sub_asset["revision"]
            and event["response"]["main_generation"] is None
            and event["response"]["text"].strip()
            for event in sub_responses
        )
        summary["paused"] = paused
        summary["selected_action"] = actions[0]["action"] if actions else None
        summary["observation"] = observations[0]["observation"] if observations else None
        summary["event_kinds"] = [event["kind"] for event in events]
        summary["sub_model_revisions"] = {
            e["role"]: e["response"]["model_revision"] for e in sub_responses
        }
        summary["checkpoint_sha256"] = digest(
            args.output_dir / "runtime/checkpoints" / f"{episode_id}.json"
        )
        summary["runtime_versions"] = {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")
        }
        summary["platform"] = platform.platform()
        summary["passed"] = all(summary["checks"].values())
        progress(
            "dispatch_completed",
            passed=summary["passed"],
            selected_action=summary["selected_action"],
            delegation_path_passed=summary["delegation_path_passed"],
            paused=paused,
        )
    except (Exception, KeyboardInterrupt) as error:
        summary["passed"] = False
        summary["error"] = {"type": type(error).__name__, "message": str(error)}
        (args.output_dir / "exception.txt").write_text(traceback.format_exc())
        progress("probe_failed", **summary["error"])
    finally:
        runner = runtime = main_client = sub_client = None
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].backends.mps.is_available():
            torch = sys.modules["torch"]
            torch.mps.synchronize()
            torch.mps.empty_cache()
            summary["mps_allocated_after_release"] = torch.mps.current_allocated_memory()
        summary["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output_dir / "summary.json", summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
