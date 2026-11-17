"""Resolve training reward from terminal candidate and independent grading status."""

from collections.abc import Callable

from copatch_rl.contracts import EpisodeRecord, ErrorCode, GraderResult

Grade = Callable[[str, str], GraderResult]
_CANDIDATE_FAILURES = {
    ErrorCode.INVALID_ACTION,
    ErrorCode.PERMISSION_DENIED,
    ErrorCode.TEST_FAILED,
    ErrorCode.INVALID_CODE,
    ErrorCode.TIMEOUT,
    ErrorCode.BUDGET_EXHAUSTED,
}


def reward_episode(record: EpisodeRecord, grade: Grade) -> EpisodeRecord:
    """Return a new host record. An absent reward denotes infrastructure failure."""
    values = record.model_dump()
    if record.ended_by == ErrorCode.SUBMITTED:
        if record.final_snapshot_id is None:
            raise ValueError("Submitted episode lacks a final snapshot")
        result = grade(record.final_snapshot_id, record.task_id)
        values["grade"] = result
        values["reward"] = (
            None if result.status == ErrorCode.INFRA_ERROR else float(result.status == "SUCCESS")
        )
    elif record.ended_by in _CANDIDATE_FAILURES:
        values.update(grade=None, reward=0.0)
    else:
        values.update(grade=None, reward=None)
    return EpisodeRecord.model_validate(values)
