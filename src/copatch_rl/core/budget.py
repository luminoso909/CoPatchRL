"""Host-enforced, serializable episode budgets."""

from dataclasses import asdict, dataclass
from time import time

from copatch_rl.contracts import Budget, ToolName


class BudgetExceeded(RuntimeError):
    """A hard episode limit has been reached."""


@dataclass
class BudgetState:
    limits: Budget
    started_at: float
    main_steps: int = 0
    sub_calls: int = 0
    public_tests: int = 0
    revisions: int = 0
    generated_tokens: int = 0

    @property
    def remaining_steps(self) -> int:
        return max(0, self.limits.max_main_steps - self.main_steps)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.limits.max_generated_tokens - self.generated_tokens)

    def remaining_seconds(self) -> float:
        return max(0.0, self.started_at + self.limits.wall_time_seconds - time())

    def check_time(self) -> None:
        if self.remaining_seconds() <= 0:
            raise BudgetExceeded("wall time budget exhausted")

    def begin_main(self) -> None:
        self.check_time()
        if self.remaining_steps == 0 or self.remaining_tokens == 0:
            raise BudgetExceeded("Main step or generated-token budget exhausted")
        self.main_steps += 1

    def reserve_tool(self, tool: ToolName) -> None:
        self.check_time()
        field, limit = {
            ToolName.CALL_PLANNER: ("sub_calls", self.limits.max_sub_calls),
            ToolName.CALL_CODER: ("sub_calls", self.limits.max_sub_calls),
            ToolName.CALL_REVIEWER: ("sub_calls", self.limits.max_sub_calls),
            ToolName.RUN_PUBLIC_TESTS: ("public_tests", self.limits.max_public_tests),
            ToolName.APPLY_PATCH: ("revisions", self.limits.max_code_revisions),
        }.get(tool, ("", 0))
        if field:
            if getattr(self, field) >= limit:
                raise BudgetExceeded(f"{field} budget exhausted")
            setattr(self, field, getattr(self, field) + 1)

    def charge_tokens(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("invalid token usage")
        self.generated_tokens += count
        if self.generated_tokens > self.limits.max_generated_tokens:
            raise BudgetExceeded("model exceeded its offered output-token limit")

    def dump(self) -> dict:
        return {**asdict(self), "limits": self.limits.model_dump(mode="json")}

    @classmethod
    def restore(cls, value: dict) -> "BudgetState":
        fields = dict(value)
        fields["limits"] = Budget.model_validate(fields["limits"])
        result = cls(**fields)
        for name in ("main_steps", "sub_calls", "public_tests", "revisions", "generated_tokens"):
            if type(getattr(result, name)) is not int or getattr(result, name) < 0:
                raise ValueError("invalid checkpoint budget")
        return result
