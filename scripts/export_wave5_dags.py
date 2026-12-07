"""Rebuild the private Wave 5 episode tables from the released, sealed local archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterable
from itertools import groupby
from pathlib import Path

import yaml

ROOT = Path("artifacts/wave5-heldout50")
CASES = ("django__django-13449", "django__django-14011", "pytest-dev__pytest-7490")
CASE_GROUPS = ("B0", "B3-v2", "B4-u0020", "B4-final")
GROUPS = {
    "b0": "B0",
    "b1": "B1",
    "b2": "B2",
    "b3": "B3-v2",
    "update-0020": "B4-u0020",
    "final": "B4-final",
}
SHORT = dict(searcher="S", planner="P", coder="C", reviewer="R", tester="T", main="M")


def read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def check_hash(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def short(role: str) -> str:
    return ("prev." if role.startswith("prev.") else "") + SHORT[role.removeprefix("prev.")]


def render_plan(turn: dict) -> str:
    """Render the submitted layers, even when the frozen validator rejected the edges."""
    if not turn["yaml_parsed"]:
        return "无法解析，见原文"
    block = re.search(r"```yaml\s*(.*?)```", turn["raw_output"], re.S | re.I)
    if not block:
        raise ValueError("Missing YAML in parsed turn")
    steps = yaml.safe_load(block[1])["steps"]
    return " → ".join(
        " + ".join(
            f"{short(node['agent'])}[{','.join(map(short, node['ref']))}]"
            for node in layer["agents"]
        )
        for layer in steps
    )


def enrich_turns(turns: list[dict], events: Iterable[dict]) -> list[dict]:
    # A Main response precedes its validation. Worker responses follow that validation.
    # Fixed B0/B1 plans have no Main response. Keep the recorded validity and completion.
    usage = [Counter() for _ in turns]
    validated = 0
    for event in events:
        if event["kind"] == "dag_validation":
            if (
                validated >= len(turns)
                or event["turn"] != validated + 1
                or turns[validated]["turn"] != validated + 1
                or event["dag_valid"] != turns[validated]["dag_valid"]
            ):
                raise ValueError("Validation disagrees with episode")
            validated += 1
        elif event["kind"] == "model":
            role = event["role"]
            index = validated if role == "main" else validated - 1
            if not 0 <= index < len(turns):
                raise ValueError("Unassigned model call")
            usage[index][role] += event["input_tokens"] + event["output_tokens"]
    if validated != len(turns):
        raise ValueError("Missing validation event")
    return [
        dict(
            t,
            plan=render_plan(t),
            completed_roles=t["completed_roles"] or [],
            called_roles=[r for r in counts if r != "main"],
            role_tokens=dict(counts),
            tokens=sum(counts.values()),
        )
        for t, counts in zip(turns, usage, strict=True)
    ]


def latest_episodes(path: Path) -> dict[str, dict]:
    # Append-only regrades are selected by file order, never by score.
    return {e["instance_id"]: e for e in lines(path)}


def build_rows(raw: Path) -> list[dict]:
    release = read(raw / "release.json")
    check_hash(raw / "seal-check.json", release["seal_sha256"])
    seal = read(raw / "seal-check.json")
    if release["sealed"] or release["pending"] or not seal["complete"] or seal["valid"] != 300:
        raise ValueError("Wave 5 must be complete and released")
    for name, digest in seal["files"].items():
        check_hash(raw / name, digest)
    check_hash(raw / "ledger.csv", release["files"]["ledger.csv"])
    with (raw / "ledger.csv").open(encoding="utf-8-sig", newline="") as stream:
        ledger = list(csv.DictReader(stream))
    ids = read(raw / "meta.json")["order"]
    index = {(r["group"], r["instance_id"]): r for r in ledger}
    if len(ids) != 50 or len(set(ids)) != 50 or len(ledger) != 300 or len(index) != 300:
        raise ValueError("Expected 50 distinct tasks and 300 distinct ledger entries")
    decisions = {(x["group"], x["instance_id"]): x for x in read(raw / "main_adjudication.json")}
    episodes = {g: latest_episodes(raw / g / "episodes.jsonl") for g in GROUPS}
    if any(set(es) != set(ids) for es in episodes.values()):
        raise ValueError("Episode coverage differs from frozen task list")
    rows = []
    for number, task in enumerate(ids, 1):
        for g, label in GROUPS.items():
            e = episodes[g][task]
            grade = e["grade"]
            decision = decisions.get((g, task))
            if decision and decision["patch_sha256"] != grade["patch_sha256"]:
                raise ValueError(f"Adjudication patch mismatch: {task} {g}")
            resolved = int((decision or grade)["resolved"])
            event_path = Path("ws", g, e["episode_id"], "events.jsonl")
            if event_path.as_posix() not in seal["files"]:
                raise ValueError(f"Unsealed events: {event_path}")
            turns = enrich_turns(e["turns"], lines(raw / event_path))
            total = e["prompt_tokens"] + e["completion_tokens"]
            record = index[label, task]
            if (resolved, grade["status"], int(bool(decision)), total) != (
                int(record["resolved"]),
                record["receipt"],
                int(record["manual"]),
                int(record["tokens"]),
            ) or sum(t["tokens"] for t in turns) != total:
                raise ValueError(f"Ledger or token mismatch: {task} {g}")
            rows.append(
                dict(
                    number=number,
                    instance_id=task,
                    group=label,
                    episode_id=e["episode_id"],
                    difficulty=record["difficulty"],
                    resolved=resolved,
                    receipt=grade["status"],
                    manual=int(bool(decision)),
                    adjudication=decision["reason"] if decision else "",
                    ended_by=e["ended_by"],
                    total_tokens=total,
                    turns=turns,
                )
            )
    return rows


TURN_FIELDS = (
    "plan",
    "yaml_parsed",
    "dag_valid",
    "error_type",
    "error_detail",
    "called_roles",
    "completed_roles",
    "tokens",
    "role_tokens",
    "tester_status",
    "early_stopped",
    "raw_output",
)


def flatten(row: dict) -> dict:
    cells = {k: v for k, v in row.items() if k != "turns"}
    turns = {t["turn"]: t for t in row["turns"]}
    for n in range(1, 4):
        for key in TURN_FIELDS:
            value = turns.get(n, {}).get(key)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            if isinstance(value, bool):
                value = int(value)
            cells[f"t{n}_{key}"] = value
    return cells


def turn_cell(t: dict) -> str:
    valid = "合法" if t["dag_valid"] else f"违规 · {t['error_type']}"
    calls = " ".join(f"{short(role)} {v:,}" for role, v in t["role_tokens"].items())
    done = " ".join(map(short, t["completed_roles"])) or "无"
    return f"`{t['plan']}`<br>{valid} · {t['tokens']:,}<br>调用 {calls or '无'}<br>完成 {done}"


def markdown(rows: list[dict], *, cases: bool = False) -> str:
    title = "50 题 × 6 组逐局原始 DAG"
    if cases:
        index = {(r["instance_id"], r["group"]): r for r in rows}
        rows = [index[i, g] for i in CASES for g in CASE_GROUPS]
        title = "三个案例的逐轮原始记录"
    out = [
        f"# Wave 5 · {title}",
        "",
        "本表含私有轨迹，仅供本地分析。主 B4 为 u0020，final 为长训对照。",
        "",
        "- M 为 Main，S 搜索，P 规划，R 审查，C 编码，T 测试。B0 和 B1 采用固定计划，没有 M 调用。",
        "- → 分隔计划层，+ 表示同层并行。方括号逐项列出该节点的 ref 输入，[] 表示无引用。"
        "例如 C[S,prev.T] 引用本轮 S 和最近可用的前轮 T。层次顺序本身不代表引用。",
        "- 合法性和完成角色沿用当时的回执。完成包含框架认可的预算让步或步数封顶交付，"
        "不保证代码正确或测试通过。调用按实际模型事件列出，数字为该角色当轮输入与输出 token 之和。",
        "- — 表示未进入该轮。可展开每题下方的原文核对诊断、完整 YAML、非法或截断输出。"
        "CSV 另列各轮错误、Tester 状态及结束原因。",
        "- 每个组和题目只取追加日志中的最后一条回执。* 标记原评分保留且由主表单列归因的局。"
        "第 34 题主表未补 IS_PYPY，独立诊断不参与此表。",
        "",
        "[逐局 CSV](dag_300_episodes.csv)",
    ]
    if cases:
        out.extend(["", "成败分析见仓库 `docs/实验结项报告.md` 的「三个案例」。"])
    for task, group in groupby(rows, key=lambda r: r["instance_id"]):
        batch = list(group)
        out.extend(
            [
                "",
                f"## {batch[0]['number']:02d} · {task} · {batch[0]['difficulty']}",
                "",
                "|组别|主表|总 token|Turn 1|Turn 2|Turn 3|",
                "|---|---|---:|---|---|---|",
            ]
        )
        for r in batch:
            result = ("解决" if r["resolved"] else "未解") + ("*" if r["manual"] else "")
            turns = [turn_cell(t) for t in r["turns"]]
            cells = [
                r["group"],
                result,
                f"{r['total_tokens']:,}",
                *turns,
                *(["—"] * (3 - len(turns))),
            ]
            out.append("|" + "|".join(cells) + "|")
        out.extend(["", "<details><summary>查看逐轮原文与停止原因</summary>", ""])
        for r in batch:
            out.extend(
                [
                    f"**{r['group']}** · `{r['episode_id']}` · "
                    f"`{r['receipt']}` · `{r['ended_by']}`",
                    "",
                ]
            )
            for t in r["turns"]:
                out.extend([f"Turn {t['turn']} · Tester `{t['tester_status']}`", ""])
                if t["error_detail"]:
                    out.extend(["<pre>" + html.escape(t["error_detail"]) + "</pre>", ""])
                out.extend(["<pre>" + html.escape(t["raw_output"] or "") + "</pre>", ""])
        out.append("</details>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw_backup")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    rows = build_rows(args.raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / "dag_300_episodes"
    csv_path = base.with_suffix(".csv")
    full_path = base.with_suffix(".md")
    cases_path = args.output_dir / "case_traces.md"
    for path in (csv_path, full_path, cases_path):
        path.touch(mode=0o600)
        path.chmod(0o600)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flatten(rows[0])))
        writer.writeheader()
        writer.writerows(map(flatten, rows))
    full_path.write_text(markdown(rows), encoding="utf-8")
    cases_path.write_text(markdown(rows, cases=True), encoding="utf-8")
    print(f"{base} · {len(rows)} episodes · {sum(len(r['turns']) for r in rows)} turns")


if __name__ == "__main__":
    main()
