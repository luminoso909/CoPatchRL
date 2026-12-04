"""Run Wave 2: B3 SFT training, dual artifact export (b3_sft_lora/ + b3_merged/), and verify."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from copatch_rl.pipelines import load_sft_samples_jsonl, run_sft_pipeline
from copatch_rl.training.config import load_training_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 2: Train B3 SFT and export dual artifacts.")
    parser.add_argument("--samples", type=Path, required=True, help="Filtered SFTSample JSONL.")
    parser.add_argument("--base-model", type=Path, required=True, help="Local Qwen3-1.7B path.")
    parser.add_argument("--config", type=Path, default=Path("configs/training.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/wave2_b3"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-dual-verify", action="store_true")
    args = parser.parse_args(argv)

    settings = load_training_settings(args.config)
    samples = load_sft_samples_jsonl(args.samples)
    report = run_sft_pipeline(
        samples,
        base_model_path=args.base_model,
        settings=settings,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        verify_dual_export=not args.skip_dual_verify,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
