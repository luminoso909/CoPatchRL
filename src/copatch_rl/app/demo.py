"""Hand-written synthetic demonstrations; candidate Python is never executed here."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from copatch_rl.contracts import (
    Action,
    Budget,
    Message,
    ModelResponse,
    Role,
    RunConfig,
    TaskSpec,
    TokenUsage,
    ToolName,
    TraceContext,
)
from copatch_rl.harness.fixtures import FixtureBackend
from copatch_rl.harness.workflow import Runtime

INITIAL = "def count_positive(values):\n    return 0\n"
WRONG = "def count_positive(values):\n    return sum(value >= 0 for value in values)\n"
CORRECT = "def count_positive(values):\n    return sum(value > 0 for value in values)\n"


def patch(before: str, after: str) -> str:
    """Exact full-file unified hunk, including valid unchanged replacement on fixed reruns."""
    old, new = before.splitlines(), after.splitlines()
    return (
        "--- a/solution.py\n+++ b/solution.py\n"
        f"@@ -1,{len(old)} +1,{len(new)} @@\n"
        + "".join("-" + line + "\n" for line in old)
        + "".join("+" + line + "\n" for line in new)
    )


@dataclass(frozen=True)
class DemoConfig:
    path: str


class DemoClient:
    synthetic = True

    def __init__(self, path: str) -> None:
        if path not in {"direct", "repair"}:
            raise ValueError("unknown synthetic demonstration")
        self.config = DemoConfig(path)
        self.identity = "handwritten-count-positive-v1"
        self.calls = 0

    def generate(self, role, messages, tools, config, trace_ctx) -> ModelResponse:
        return self.generate_limited(
            role, messages, tools, config, trace_ctx, max_output_tokens=1, timeout=60
        )

    def generate_limited(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
        *,
        max_output_tokens: int,
        timeout: float,
    ) -> ModelResponse:
        if max_output_tokens < 1 or timeout <= 0:
            raise ValueError("synthetic generation budget exhausted")
        self.calls += 1
        action = self._action(role, messages, trace_ctx) if tools else None
        if action is not None and action.tool_name not in tools:
            raise ValueError("synthetic action was not offered to this role")
        text = ""
        if not tools:
            if role == Role.CODER:
                request = json.loads(messages[-1].content)
                before = request["files"]["solution.py"]
                after = WRONG if self.config.path == "repair" and before == INITIAL else CORRECT
                text = json.dumps({"path": "solution.py", "patch": patch(before, after)})
            elif role == Role.REVIEWER:
                text = "Zero is not positive: use a strict greater-than comparison."
            else:
                text = "Implement the function, check zero and negative inputs, then submit."
        return ModelResponse(
            requested_model="synthetic-demo",
            returned_model="synthetic-demo",
            model_revision="handwritten-v1",
            text=text,
            action=action,
            raw_tool_call=action.model_dump(mode="json") if action else None,
            stop_reason="tool_call" if action else "stop",
            usage=TokenUsage(input_tokens=len(messages), output_tokens=1),
            elapsed_ms=0,
        )

    def _action(self, role: Role, messages: Sequence[Message], trace: TraceContext) -> Action:
        step = trace.main_step
        repair = self.config.path == "repair"
        if role == Role.CODER:
            phases = (
                ["read", "patch", "test", "patch", "test", "submit"]
                if repair
                else ["read", "patch", "test", "submit"]
            )
        else:
            phases = (
                ["code", "patch", "test", "review", "code", "patch", "test", "submit"]
                if repair
                else ["code", "patch", "test", "submit"]
            )
        if step >= len(phases):
            raise ValueError("synthetic script exhausted")
        phase = phases[step]
        if phase == "code":
            tool, arguments = (
                ToolName.CALL_CODER,
                {
                    "instruction": "Count strictly positive values; repair using public feedback.",
                    "files": ["solution.py"],
                },
            )
        elif phase == "read":
            tool, arguments = ToolName.READ_FILE, {"path": "solution.py"}
        elif phase == "patch":
            if role == Role.CODER:
                before = INITIAL if step == 1 else WRONG
                after = WRONG if repair and step == 1 else CORRECT
                arguments = {"path": "solution.py", "patch": patch(before, after)}
            else:
                arguments = self._candidate(messages)
            tool = ToolName.APPLY_PATCH
        elif phase == "test":
            tool, arguments = ToolName.RUN_PUBLIC_TESTS, {"test_suite_id": "demo-public"}
        elif phase == "review":
            context = json.loads(messages[2].content)
            tool, arguments = (
                ToolName.CALL_REVIEWER,
                {"code_hash": context["current_code_hash"], "focus": "Explain the public failure."},
            )
        else:
            tool, arguments = ToolName.SUBMIT, {"reason": "Synthetic public scenario completed."}
        return Action(tool_name=tool, arguments=arguments, main_step=step)

    @staticmethod
    def _candidate(messages: Sequence[Message]) -> dict:
        for message in reversed(messages):
            if message.role != "user":
                continue
            value = json.loads(message.content)
            candidate = value.get("observation", {}).get("data", {}).get("candidate")
            if candidate:
                return candidate
        raise ValueError("no candidate in public context")


def build_demo(
    artifacts: Path, run_id: str, path: str = "direct", workflow: str = "dynamic"
) -> tuple[Runtime, TaskSpec, RunConfig]:
    client = DemoClient(path)
    task = TaskSpec(
        task_id="demo-count-positive",
        description="Count values strictly greater than zero.",
        entrypoint="count_positive",
        allowed_files=("solution.py",),
        public_suite_id="demo-public",
        budget=Budget(
            max_main_steps=20,
            max_sub_calls=8,
            max_public_tests=4,
            max_code_revisions=4,
            max_generated_tokens=4096,
            wall_time_seconds=300,
        ),
        split="smoke",
        task_family="handwritten",
        difficulty="small",
        kind="function",
        source_revision="handwritten-v1",
        initial_snapshot="demo-initial",
        private_suite_id="host-only-demo-ungraded",
    )
    backend = FixtureBackend(
        {"solution.py": INITIAL},
        workspace_id=run_id,
        task_id=task.task_id,
        suite_id=task.public_suite_id,
        public_results=["TEST_FAILED", "SUCCESS"] if path == "repair" else ["SUCCESS", "SUCCESS"],
    )
    runtime = Runtime(
        client,
        {role: client for role in (Role.PLANNER, Role.CODER, Role.REVIEWER)},
        backend,
        Path(artifacts),
        workflow=workflow,
    )
    return runtime, task, RunConfig(mode="local", policy_version="synthetic-demo-v1", seed=42)
