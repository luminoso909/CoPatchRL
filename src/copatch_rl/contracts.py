"""Public task inputs, host grading receipts, topology records, and training contracts."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

CONTRACT_VERSION = 3
NonEmpty = Annotated[str, StringConstraints(min_length=1)]
LogProbability = Annotated[FiniteFloat, Field(le=0)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Role(StrEnum):
    MAIN = "main"
    SEARCHER = "searcher"
    PLANNER = "planner"
    CODER = "coder"
    REVIEWER = "reviewer"
    TESTER = "tester"


SUB_ROLES: frozenset[Role] = frozenset(
    {Role.SEARCHER, Role.PLANNER, Role.CODER, Role.REVIEWER, Role.TESTER}
)
READONLY_ROLES: frozenset[Role] = frozenset({Role.SEARCHER, Role.PLANNER, Role.REVIEWER})


class ExperimentGroup(StrEnum):
    B0 = "b0"
    B1 = "b1"
    B2 = "b2"
    B3 = "b3"
    B4 = "b4"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


DIFFICULTY_NODE_CAP: dict[Difficulty, int] = {
    Difficulty.EASY: 3,
    Difficulty.MEDIUM: 4,
    Difficulty.HARD: 5,
}


class TesterStatus(StrEnum):
    __test__ = False

    REPRO_VERIFIED_PASS = "repro_verified_pass"
    REGRESSION_FAILED = "regression_failed"
    REPRO_FAILED_ON_CANDIDATE = "repro_failed_on_candidate"
    REPRO_DID_NOT_FAIL_ON_BASE = "repro_did_not_fail_on_base"
    NO_TESTS_COLLECTED = "no_tests_collected"
    TIMEOUT = "timeout"
    NOT_RUN = "not_run"


class TopologyErrorType(StrEnum):
    NONE = "none"
    YAML_PARSE_ERROR = "yaml_parse_error"
    SCHEMA_ERROR = "schema_error"
    DAG_RULE_ERROR = "dag_rule_error"


class ErrorCode(StrEnum):
    EARLY_STOPPED = "EARLY_STOPPED"
    MAX_TURNS_REACHED = "MAX_TURNS_REACHED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    DELIVERY_FAULT = "DELIVERY_FAULT"
    INFRA_ERROR = "INFRA_ERROR"


class _PublicTaskFields(ContractModel):
    instance_id: NonEmpty
    repo: NonEmpty
    base_commit: NonEmpty
    problem_statement: NonEmpty


class PublicTaskSpec(_PublicTaskFields):
    """Only the task fields permitted inside model prompts."""


class TaskSpec(_PublicTaskFields):
    """Host task metadata. Always call public_view() before constructing model inputs."""

    schema_version: Literal[3] = CONTRACT_VERSION
    split: Literal["train", "sft_synthetic", "dev", "heldout", "smoke"]
    source: Literal["swe_gym", "swe_gym_lite", "swe_bench_verified", "local_fixture"]
    image_tag: NonEmpty | None = None
    difficulty: Difficulty = Field(repr=False)
    difficulty_basis: Literal["patch_size", "human_time", "fixture"] = Field(repr=False)
    reference_patch: str | None = Field(default=None, repr=False)
    fail_to_pass: tuple[str, ...] = Field(default=(), repr=False)
    pass_to_pass: tuple[str, ...] = Field(default=(), repr=False)

    def public_view(self) -> PublicTaskSpec:
        public_fields = set(PublicTaskSpec.model_fields)
        return PublicTaskSpec.model_validate(self.model_dump(include=public_fields))


class RunConfig(ContractModel):
    experiment_group: ExperimentGroup
    mode: Literal["local", "hybrid"] = "local"
    policy_version: NonEmpty
    seed: NonNegativeInt = 0


class TurnOutcome(ContractModel):
    """Structured per-turn topology and tester outcome."""

    turn: Literal[1, 2, 3]
    diagnosis: str = ""
    raw_output: str = ""
    yaml_parsed: bool
    dag_valid: bool
    error_type: TopologyErrorType = TopologyErrorType.NONE
    error_detail: str | None = None
    num_nodes: NonNegativeInt = 0
    num_edges: NonNegativeInt = 0
    num_steps: NonNegativeInt = 0
    roles: tuple[Role, ...] = ()
    completed_roles: tuple[Role, ...] | None = None  # Older records contain only the planned DAG.
    tester_status: TesterStatus = TesterStatus.NOT_RUN
    early_stopped: bool = False

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.dag_valid:
            if not self.yaml_parsed or self.error_type != TopologyErrorType.NONE:
                raise ValueError("a valid DAG must be YAML-parsed with error_type=none")
            if not 2 <= self.num_nodes <= 5:
                raise ValueError("a valid DAG must have between 2 and 5 nodes")
            if not 2 <= self.num_steps <= self.num_nodes:
                raise ValueError("a valid DAG must have 2 <= num_steps <= num_nodes")
        else:
            if self.error_type == TopologyErrorType.NONE:
                raise ValueError("an invalid turn must report a topology error_type")
            if self.early_stopped:
                raise ValueError("an invalid turn cannot trigger early stopping")
        if self.early_stopped and self.tester_status != TesterStatus.REPRO_VERIFIED_PASS:
            raise ValueError("early stopping requires tester_status == repro_verified_pass")
        return self


class PatchArtifact(ContractModel):
    """Exported candidate patch relative to base_commit with real-apply hash verification."""

    instance_id: NonEmpty
    base_commit: NonEmpty
    patch_text: str
    patch_sha256: NonEmpty
    is_empty: bool
    added_files: tuple[str, ...] = ()
    changed_files: tuple[str, ...] = ()
    deleted_files: tuple[str, ...] = ()
    file_sha256: dict[str, str] = Field(default_factory=dict)
    apply_verified: bool
    verification_error: str | None = None
    image_tag: NonEmpty | None = None

    @model_validator(mode="after")
    def check_empty_alignment(self) -> Self:
        if self.is_empty and self.patch_text != "":
            raise ValueError("is_empty=True requires an empty patch_text")
        if not self.is_empty and self.patch_text == "":
            raise ValueError("is_empty=False requires nonempty patch_text")
        return self


class GraderResult(ContractModel):
    """Official SWE hidden-grader receipt. Only host evaluation and training consume it."""

    instance_id: NonEmpty
    base_commit: NonEmpty
    patch_sha256: NonEmpty
    image_tag: NonEmpty | None = None
    status: Literal["GRADED", "EMPTY_PATCH", "CANDIDATE_ERROR", "DELIVERY_FAULT", "INFRA_ERROR"]
    f2p_passed: NonNegativeInt | None = None
    f2p_total: PositiveInt | None = None
    p2p_passed: NonNegativeInt | None = None
    p2p_total: NonNegativeInt | None = None
    no_regression_tests: bool = False
    resolved: bool = False
    error_detail: str | None = None

    @property
    def scored(self) -> bool:
        return self.status in ("GRADED", "EMPTY_PATCH", "CANDIDATE_ERROR")

    @model_validator(mode="after")
    def check_grade_counts(self) -> Self:
        counts = (self.f2p_passed, self.f2p_total, self.p2p_passed, self.p2p_total)
        if self.status == "GRADED":
            if any(value is None for value in counts):
                raise ValueError("GRADED receipt requires all f2p and p2p counts")
            assert self.f2p_passed is not None and self.f2p_total is not None
            assert self.p2p_passed is not None and self.p2p_total is not None
            if self.f2p_passed > self.f2p_total or self.p2p_passed > self.p2p_total:
                raise ValueError("passed count cannot exceed total test count")
            if self.no_regression_tests != (self.p2p_total == 0):
                raise ValueError("no_regression_tests must match p2p_total == 0")
            expected_resolved = self.f2p_passed == self.f2p_total and (
                self.p2p_total == 0 or self.p2p_passed == self.p2p_total
            )
            if self.resolved != expected_resolved:
                raise ValueError("resolved must match all f2p and p2p tests passing")
        else:
            if self.resolved:
                raise ValueError(f"status {self.status!r} cannot be resolved=True")
            if self.status in ("CANDIDATE_ERROR", "DELIVERY_FAULT", "INFRA_ERROR") and any(
                value is not None for value in counts
            ):
                raise ValueError(f"status {self.status!r} must not include test counts")
        return self


class RewardBreakdown(ContractModel):
    """Exact decomposition of the v3 single-settlement episodic reward."""

    r_code: FiniteFloat
    r_turn: FiniteFloat
    r_topo: FiniteFloat
    total: FiniteFloat
    resolved: bool
    r_f2p: FiniteFloat
    r_p2p: FiniteFloat
    no_regression_tests: bool
    per_turn_topo: tuple[FiniteFloat, ...]
    per_turn_s_complex: tuple[FiniteFloat | None, ...]
    difficulty: Difficulty


class MainGeneration(ContractModel):
    """Exact token sequence and aligned sampling data for one Main turn."""

    turn: Literal[1, 2, 3]
    input_ids: tuple[NonNegativeInt, ...] = Field(min_length=1)
    generated_ids: tuple[NonNegativeInt, ...] = Field(min_length=1)
    old_logprobs: tuple[LogProbability, ...]
    loss_mask: tuple[bool, ...]
    generation_params: dict[str, JsonValue]

    @model_validator(mode="after")
    def check_token_alignment(self) -> Self:
        generated_count = len(self.generated_ids)
        if len(self.old_logprobs) != generated_count or len(self.loss_mask) != generated_count:
            raise ValueError("generated_ids, old_logprobs and loss_mask must have the same length")
        return self


class EpisodeRecord(ContractModel):
    """Host-only episode record binding topology, verified patch, grade, and reward."""

    schema_version: Literal[3] = CONTRACT_VERSION
    instance_id: NonEmpty
    run_id: NonEmpty
    episode_id: NonEmpty
    root_session_id: NonEmpty
    group_id: NonEmpty | None = None
    experiment_group: ExperimentGroup
    policy_version: NonEmpty
    base_commit: NonEmpty
    model_revisions: dict[Role, NonEmpty] = Field(default_factory=dict)
    ended_by: ErrorCode
    turns: tuple[TurnOutcome, ...] = ()
    patch: PatchArtifact | None = None
    grade: GraderResult | None = None
    reward_breakdown: RewardBreakdown | None = None
    reward: FiniteFloat | None = None
    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0
    elapsed_s: Annotated[FiniteFloat, Field(ge=0)] = 0.0
    public_pass_official_fail: bool = False

    @model_validator(mode="after")
    def check_identities(self) -> Self:
        if self.patch is not None and (
            self.patch.instance_id != self.instance_id or self.patch.base_commit != self.base_commit
        ):
            raise ValueError("patch artifact must match episode instance_id and base_commit")
        if self.grade is not None:
            if self.patch is None:
                raise ValueError("grade requires a patch artifact")
            if (
                self.grade.instance_id != self.instance_id
                or self.grade.base_commit != self.base_commit
                or self.grade.patch_sha256 != self.patch.patch_sha256
            ):
                raise ValueError("grade must match the episode instance, commit, and patch hash")
        if (
            self.reward_breakdown is not None
            and self.reward is not None
            and abs(self.reward_breakdown.total - self.reward) > 1e-9
        ):
            raise ValueError("reward must match reward_breakdown.total")
        return self


class Trajectory(ContractModel):
    """Training-side GRPO rollout bound to its initial commit and sampling policy."""

    episode: EpisodeRecord
    base_commit: NonEmpty
    env_seed: NonNegativeInt
    main_generations: tuple[MainGeneration, ...]

    @model_validator(mode="after")
    def check_group(self) -> Self:
        if self.episode.group_id is None:
            raise ValueError("a training trajectory must belong to a rollout group")
        if self.episode.base_commit != self.base_commit:
            raise ValueError("trajectory base_commit must match its episode")
        return self


class SFTSample(ContractModel):
    """One turn-level Main SFT demonstration (real containerized run or text-only synthetic)."""

    source: Literal["real_run", "synthetic"]
    instance_id: NonEmpty
    episode_id: NonEmpty
    turn: Literal[1, 2, 3]
    visible_context: NonEmpty
    target_output: NonEmpty
    prior_roles: tuple[Role, ...] = ()
    difficulty: Difficulty
    score_status: Literal["graded", "not_executed"]
    grade: GraderResult | None = None

    @model_validator(mode="after")
    def check_source_score_separation(self) -> Self:
        if self.source == "synthetic":
            if self.score_status != "not_executed" or self.grade is not None:
                raise ValueError("synthetic SFT samples must record score_status='not_executed'")
        else:
            if self.score_status != "graded" or self.grade is None:
                raise ValueError("real_run SFT samples must attach an official grade receipt")
            if self.grade.instance_id != self.instance_id:
                raise ValueError("real_run SFT grade must match sample instance_id")
        return self
