"""Deterministic, reconcilable evaluation reports.

Six artifacts are written per run: per_task.jsonl, summary.json, splits.csv,
cost.csv, failures.md and protocol.json. No timestamps and no private grading
material are written, so two runs over the same input are byte-identical.
"""

from __future__ import annotations

import csv
import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from copatch_rl.evaluation.conditions import Condition
from copatch_rl.evaluation.metrics import TaskRecord, by_group, paired_family_bootstrap, summarize

ROW_FIELDS = (
    "task_id",
    "family",
    "seed",
    "status",
    "initial_pass",
    "final_pass",
    "cost",
    "public_pass",
)

PROTOCOL_KEYS = frozenset(
    {
        "run_id",
        "condition",
        "protocol_version",
        "commit",
        "git_commit",
        "seeds",
        "layers",
        "modes",
        "models",
        "main",
        "main_base",
        "main_lora",
        "tokenizer",
        "budget",
        "tools",
        "tool_schema_hash",
        "harness_version",
        "grader_version",
        "test_interface_version",
        "error_rules_hash",
        "termination_hash",
        "statistics_hash",
        "decoding_hash",
        "dataset",
        "dataset_hash",
        "manifest_hash",
        "image_digest",
        "model_revision",
        "prompt_hash",
        "temperature",
        "output_limit",
        "log_version",
        "max_main_steps",
        "max_sub_calls",
        "max_public_tests",
        "max_code_revisions",
        "max_generated_tokens",
        "wall_time_seconds",
    }
)

# Defense in depth: allowed keys can still hold free text.
REDACT = ("private", "secret", "password", "token", "api_key")


def _scrub(value: object, dropped: set[str], allowed: frozenset[str] = PROTOCOL_KEYS) -> object:
    """Allowlist-only copy of the protocol; unknown keys are dropped by name."""
    if isinstance(value, Mapping):
        clean: dict[str, object] = {}
        for key, item in value.items():
            name = str(key)
            if name.lower() in allowed:
                clean[name] = _scrub(item, dropped, allowed)
            else:
                dropped.add(name)
        return clean
    if isinstance(value, (list, tuple)):
        return [_scrub(item, dropped, allowed) for item in value]
    if isinstance(value, str) and any(word in value.lower() for word in REDACT):
        return "[redacted]"
    return value


def _row(record: TaskRecord) -> dict[str, object]:
    row = {name: getattr(record, name) for name in ROW_FIELDS}
    if record.terminated_by is not None:
        row["terminated_by"] = record.terminated_by
    if record.episode_id is not None:
        row["episode_id"] = record.episode_id
    for name in ("layer", "mode", "telemetry"):
        if getattr(record, name) is not None:
            row[name] = getattr(record, name)
    return row


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_report(
    directory: Path | str,
    *,
    run_id: str,
    condition: str,
    protocol: Mapping[str, object],
    records: Sequence[TaskRecord],
    mock: bool = False,
) -> dict[str, Path]:
    """Write the six artifacts; return their paths."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    ordered = sorted(records, key=lambda record: (record.task_id, record.seed))
    summary = summarize(ordered)
    groups = by_group(ordered, lambda record: record.family)

    per_task = target / "per_task.jsonl"
    with per_task.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(_row(record), sort_keys=True, ensure_ascii=False) + "\n")

    summary_path = target / "summary.json"
    _write_json(
        summary_path,
        {
            "run_id": run_id,
            "condition": condition,
            "mock": bool(mock),
            "tasks": summary.tasks,
            "summary": asdict(summary),
            "splits": {name: asdict(item) for name, item in groups.items()},
            "by_seed": {
                name: asdict(item)
                for name, item in by_group(ordered, lambda r: str(r.seed)).items()
            },
            "by_layer_mode": {
                name: asdict(item)
                for name, item in by_group(
                    ordered, lambda r: f"{r.layer or 'unknown'}/{r.mode or 'unknown'}"
                ).items()
            },
            "behavior": summarize_behavior(ordered),
        },
    )

    splits_path = target / "splits.csv"
    _write_csv(
        splits_path,
        (
            "family",
            "tasks",
            "evaluated",
            "success",
            "infra",
            "all_pass",
            "cost_per_attempt",
        ),
        [
            (
                name,
                item.tasks,
                item.evaluated,
                item.success,
                item.infra,
                "" if item.final_all_pass is None else f"{item.final_all_pass:.6f}",
                "" if item.cost_per_attempt is None else f"{item.cost_per_attempt:.6f}",
            )
            for name, item in groups.items()
        ],
    )

    cost_path = target / "cost.csv"
    _write_csv(
        cost_path,
        ("task_id", "family", "seed", "cost"),
        [
            (
                record.task_id,
                record.family,
                record.seed,
                "" if record.cost is None else f"{record.cost:.6f}",
            )
            for record in ordered
        ],
    )

    failures_path = target / "failures.md"
    failed = [record for record in ordered if record.status != "SUCCESS"]
    lines = ["# Failures", ""]
    if mock:
        lines = [
            "> **MOCK DATA** — 本次报告含 Mock 结果，不得作为正式实验结论。",
            "",
        ] + lines
    lines.append(f"run: `{run_id}` · condition: `{condition}`")
    lines.append("")
    lines.append(f"- total: {summary.tasks}")
    lines.append(f"- evaluated: {summary.evaluated}")
    lines.append(f"- infra_error: {summary.infra}")
    lines.append(f"- unknown cost rows: {summary.unknown_cost_rows}")
    lines.append(f"- failed rows: {len(failed)}")
    lines.append("")
    if failed:
        lines.append("| task_id | family | seed | status | terminated_by |")
        lines.append("| --- | --- | --- | --- | --- |")
        for record in failed:
            lines.append(
                f"| {record.task_id} | {record.family} | {record.seed} | "
                f"{record.status} | {record.terminated_by or ''} |"
            )
    else:
        lines.append("_no failures_")
    failures_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    protocol_path = target / "protocol.json"
    dropped: set[str] = set()
    allowed = PROTOCOL_KEYS
    if set(protocol) == set(Condition.model_fields):
        # Typed frozen controls contain IDs and digests, never test contents.
        Condition.model_validate(protocol)
        allowed |= frozenset(
            {
                "group",
                "layer",
                "mode",
                "offline",
                "sft_origin",
                "sub_models",
                "tasks",
                "planner",
                "coder",
                "reviewer",
                "task_id",
                "snapshot_hash",
                "public_suite_hash",
                "private_suite_hash",
                "allowed_files",
                "entry",
                "owner",
                "reference",
                "kind",
                "availability",
                "evidence",
            }
        )
    _write_json(
        protocol_path,
        {
            "run_id": run_id,
            "condition": condition,
            "protocol": _scrub(dict(protocol), dropped, allowed),
            "protocol_dropped_keys": sorted(dropped),
        },
    )

    return {
        "per_task": per_task,
        "summary": summary_path,
        "splits": splits_path,
        "cost": cost_path,
        "failures": failures_path,
        "protocol": protocol_path,
    }


def summarize_behavior(records: Sequence[TaskRecord]) -> dict[str, object]:
    """Aggregate only observed values; incomplete usage remains unknown."""
    telemetry = [row.telemetry for row in records]
    result: dict[str, object] = {}
    for field in (
        "input_tokens",
        "output_tokens",
        "unknown_usage_calls",
        "valid_actions",
        "total_actions",
        "wall_seconds",
    ):
        values = [item.get(field) if item is not None else None for item in telemetry]
        result[field] = (
            sum(values) if values and all(value is not None for value in values) else None
        )
    calls = [item.get("role_calls") if item is not None else None for item in telemetry]
    result["role_calls"] = (
        {
            role: sum(value.get(role, 0) for value in calls)
            for role in ("main", "planner", "coder", "reviewer")
        }
        if calls and all(isinstance(value, dict) for value in calls)
        else None
    )
    total, valid = result["total_actions"], result["valid_actions"]
    result["valid_action_rate"] = valid / total if total and valid is not None else None
    return result


def write_comparison_report(
    directory: Path, records: Mapping[str, Sequence[TaskRecord]], *, mock: bool
) -> dict[str, Path]:
    """Separate condition/layer/mode strata and seeds; produce a standalone SVG."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition, values in sorted(records.items()):
        strata: dict[tuple[str | None, str | None, int], list[TaskRecord]] = {}
        for value in values:
            strata.setdefault((value.layer, value.mode, value.seed), []).append(value)
        for (layer, mode, seed), subset in sorted(strata.items()):
            rows.append(
                {
                    "condition": condition,
                    "layer": layer,
                    "mode": mode,
                    "seed": seed,
                    **asdict(summarize(subset)),
                    "behavior": summarize_behavior(subset),
                }
            )
    paired = []
    c_rows, d_rows = records.get("C", ()), records.get("D", ())
    strata = sorted({(row.layer, row.mode, row.seed) for row in (*c_rows, *d_rows)})
    for layer, mode, seed in strata:
        left = [row for row in c_rows if (row.layer, row.mode, row.seed) == (layer, mode, seed)]
        right = [row for row in d_rows if (row.layer, row.mode, row.seed) == (layer, mode, seed)]
        result = {
            "layer": layer,
            "mode": mode,
            "seed": seed,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "bootstrap_seed": 0,
            "draws": 1000,
        }
        if not left or not right:
            result["reason"] = "C/D pair unavailable"
        else:
            delta, low, high = paired_family_bootstrap(left, right, seed=0, draws=1000)
            result["delta"] = delta
            if len({row.family for row in left}) < 2:
                result["reason"] = "fewer than two independent families; descriptive only"
            else:
                result.update(ci_low=low, ci_high=high, reason="paired family bootstrap")
        paired.append(result)
    path = target / "comparison.json"
    _write_json(
        path,
        {
            "mock": mock,
            "strata": rows,
            "paired_d_minus_c": paired,
            "missing_policy": "all attempted task-seed rows remain in denominator",
        },
    )
    csv_path = target / "comparison.csv"
    fields = (
        "condition",
        "layer",
        "mode",
        "seed",
        "source_tasks",
        "tasks",
        "evaluated",
        "infra",
        "final_all_pass",
        "cost_per_attempt",
    )
    _write_csv(csv_path, fields, [[row.get(field) for field in fields] for row in rows])
    height = 70 + 35 * len(rows)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{height}" '
        'role="img" aria-label="All-pass by condition, layer, mode and seed">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="20" y="25">{"SYNTHETIC / MOCK — " if mock else ""}'
        "All-pass; complete task-seed denominator</text>",
    ]
    for index, row in enumerate(rows):
        y = 60 + index * 35
        label = html.escape(
            f"{row['condition']} / {row['layer']} / {row['mode']} / seed {row['seed']}"
        )
        value = row["final_all_pass"]
        width = 0 if value is None else 400 * value
        text = "NA" if value is None else f"{value:.1%}"
        svg.extend(
            [
                f'<text x="20" y="{y}">{label}</text>',
                f'<rect x="350" y="{y - 16}" width="{width:.2f}" height="20" fill="#2563eb"/>',
                f'<text x="770" y="{y}">{text}</text>',
            ]
        )
    svg.append("</svg>")
    figure = target / "all_pass.svg"
    figure.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return {"comparison": path, "csv": csv_path, "figure": figure}
