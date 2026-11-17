"""Make one bounded real Sub request through the production HTTP adapter."""

import argparse
import json
from pathlib import Path

from copatch_rl.contracts import Message, Role, RunConfig, TraceContext
from copatch_rl.models.api_client import HTTPConfig, OpenAICompatibleClient
from copatch_rl.models.base import ModelCallError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = OpenAICompatibleClient(
        HTTPConfig(
            endpoint=args.endpoint,
            model=args.model,
            api_key_env=args.key_env,
            timeout=45,
            max_retries=0,
            max_new_tokens=192,
            temperature=0,
        )
    )
    trace = TraceContext(
        episode_id="stage1-hybrid-probe",
        session_id="stage1-hybrid-planner",
        main_step=0,
        policy_version="stage1-protocol-probe",
    )
    report = {
        "stage": "stage1-preflight",
        "measurement": "real_http_sub_protocol_probe",
        "endpoint": args.endpoint,
        "requested_model": args.model,
        "maximum_output_tokens": 192,
        "maximum_attempts": 1,
    }
    try:
        response = client.generate(
            Role.PLANNER,
            [
                Message(role="system", content="You are a concise code-review planner."),
                Message(
                    role="user",
                    content="Give one brief step to check a Python integer addition function.",
                ),
            ],
            (),
            RunConfig(mode="hybrid", policy_version=trace.policy_version, seed=42),
            trace,
        )
        if not response.text.strip() or response.usage is None:
            raise ValueError("real response and authoritative usage are required")
        report.update(status="passed", response=response.model_dump(mode="json"))
    except (ModelCallError, ValueError) as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report["provider"] = client.metadata_for(trace)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
