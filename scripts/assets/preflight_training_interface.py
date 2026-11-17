"""One fixed-token CPU FP32 compatibility probe using the recorded BF16 assets."""

import argparse
import json
import os
import resource
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from copatch_rl.contracts import MainGeneration
    from copatch_rl.models.local_qwen import behavior_logprobs
    from copatch_rl.training.grpo_adapter import main_logprobs

    torch.set_num_threads(4)
    started = time.monotonic()
    turn = MainGeneration.model_validate(
        json.loads((args.run_dir / "main_response.json").read_text())["main_generation"]
    )
    errors = json.loads((args.run_dir / "main_logprobs.json").read_text())["absolute_error"]
    index = max(range(len(errors)), key=errors.__getitem__)
    manifest = json.loads((args.run_dir / "main_qwen_manifest.json").read_text())
    print(json.dumps({"event": "cpu_fp32_load_started"}), flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.assets_root / manifest["logical_path"],
        dtype=torch.float32,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = (
        PeftModel.from_pretrained(
            base,
            args.run_dir / "adapter",
            local_files_only=True,
            is_trainable=True,
            autocast_adapter_dtype=False,
        )
        .to(device="cpu", dtype=torch.float32)
        .eval()
    )
    ids = torch.tensor([turn.input_ids + turn.generated_ids[:index]], device="cpu")
    print(
        json.dumps(
            {
                "event": "cpu_fp32_loaded",
                "elapsed_seconds": time.monotonic() - started,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        ),
        flush=True,
    )
    before = time.monotonic()
    with torch.no_grad():
        prefix_logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits[0, -1]
        reference = float(
            behavior_logprobs(prefix_logits, turn.generation_params["temperature"], 1.0)[
                turn.generated_ids[index]
            ]
        )
        del prefix_logits
    prefix_seconds = time.monotonic() - before
    print(
        json.dumps(
            {
                "event": "cpu_fp32_prefix_completed",
                "logprob": reference,
                "elapsed_seconds": prefix_seconds,
            }
        ),
        flush=True,
    )
    before = time.monotonic()
    current = main_logprobs(model, turn)
    selected = current[index]
    value = float(selected.detach())
    full_seconds = time.monotonic() - before
    before_backward = time.monotonic()
    (-selected).backward()
    backward_seconds = time.monotonic() - before_backward
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    frozen_with_grad = [
        name for name, p in model.named_parameters() if not p.requires_grad and p.grad is not None
    ]
    report = {
        "scope": "fixed_run2_tokens_counterfactual_fp32_policy_not_a_new_rollout",
        "device": "cpu",
        "dtype": "float32",
        "attention_implementation": model.config._attn_implementation,
        "generated_index": index,
        "atol": 1e-3,
        "temperature": turn.generation_params["temperature"],
        "bf16_recorded_old_logprob": turn.old_logprobs[index],
        "fp32_prefix_no_grad_logprob": reference,
        "fp32_full_grad_logprob": value,
        "fp32_prefix_vs_full_absolute_error": abs(value - reference),
        "same_policy_passed": abs(value - reference) <= 1e-3,
        "finite_gradients": all(g is not None and bool(torch.isfinite(g).all()) for g in gradients),
        "nonzero_gradient_tensors": sum(
            g is not None and bool(torch.count_nonzero(g)) for g in gradients
        ),
        "frozen_with_gradient": frozen_with_grad,
        "optimizer_steps": 0,
        "prefix_forward_seconds": prefix_seconds,
        "full_forward_seconds": full_seconds,
        "backward_seconds": backward_seconds,
        "total_seconds": time.monotonic() - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
