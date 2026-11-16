"""Verify assets with uv run python scripts/assets/verify.py --config ASSETS.toml."""

from copatch_rl.training.assets import main

if __name__ == "__main__":
    raise SystemExit(main())
