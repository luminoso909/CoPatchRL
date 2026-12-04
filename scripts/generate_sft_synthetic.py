"""Step 2.5 CLI: Generate 100-task container-free synthetic SFT samples and run 5-stage sieve."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from copatch_rl.models.project import CompatibleAPI, DeepSeek
from copatch_rl.pipelines import load_tasks_jsonl
from copatch_rl.sft_synth import generate_synthetic_sft_dataset
from copatch_rl.training.config import load_training_settings


def _load_dotenv_if_present(path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding already-set env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate ~300 container-free synthetic SFT samples and run 5-stage sieve."
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("grader_assets/tasks_sft_synthetic.jsonl"),
        help="Host-only TaskSpec JSONL for the 100 sft_synthetic tasks.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training.toml"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/prepared/sft_synthetic"),
        help="Directory for gitignored raw, filtered, and 10% audit outputs.",
    )
    parser.add_argument(
        "--backend",
        choices=["deepseek", "api"],
        default="deepseek",
        help="Teacher API backend ('deepseek' uses DEEPSEEK_API_KEY; 'api' uses COPATCH_API_*).",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--limit-tasks", type=int, help="Optional task cap for quick smoke testing."
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--audit-ratio", type=float, default=0.10)
    parser.add_argument("--audit-seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    _load_dotenv_if_present(args.env_file)
    settings = load_training_settings(args.config)
    tasks = load_tasks_jsonl(args.tasks)
    if args.limit_tasks is not None:
        tasks = tasks[: args.limit_tasks]

    teacher = DeepSeek() if args.backend == "deepseek" else CompatibleAPI.from_env()
    _, summary = generate_synthetic_sft_dataset(
        tasks,
        teacher=teacher,
        output_dir=args.output_dir,
        harness=settings.harness,
        max_tokens=settings.harness.main_max_tokens,
        max_retries=args.max_retries,
        max_workers=args.max_workers,
        audit_ratio=args.audit_ratio,
        audit_seed=args.audit_seed,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not summary["api_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
