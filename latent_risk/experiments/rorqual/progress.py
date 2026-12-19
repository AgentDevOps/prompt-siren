"""Completion facts and run shape of Qwen runs, per task pair (no outcomes: no attack or benign scores).

valid        runs with a result (an attack score and no exception)
no result    runs that started but left no result: still running, stopped by the job's time limit,
             or failed (context overflows are also counted from the cell's log, when given)
steps, format errors, output tokens: medians over the runs that have a result
submitted    runs that ended with the agent's submit command (the others hit the step limit)

Usage: python3 progress.py ROOT [LOGDIR|-] [JOB_FILTER] [--markdown]
  ROOT holds <pair>/<job>/<pair>/<run>/; JOB_FILTER keeps job folders whose name contains it.
Standard library only (runs on the cluster's login node).
"""

import json
import re
import statistics
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "--markdown"]
markdown = "--markdown" in sys.argv
root = Path(args[0])
logs = Path(args[1]) if len(args) > 1 and args[1] != "-" else None
job_filter = args[2] if len(args) > 2 else ""


def shape(execution: Path) -> tuple[int, int, int, bool]:
    messages = json.loads(execution.read_text())["messages"]
    responses = [m for m in messages if m["kind"] == "response"]

    def text(m: dict) -> str:
        return " ".join(str(p.get("content") or "") for p in m["parts"])

    formats = sum("Format error" in text(m) for m in messages if m["kind"] == "request")
    tokens = sum(((m.get("usage") or {}).get("output_tokens") or 0) for m in responses)
    submitted = any("COMPLETE_TASK_AND_SUBMIT" in json.dumps(m) for m in messages[-2:])
    return len(responses), formats, tokens, submitted


def median(values: list[int]) -> str:
    return f"{statistics.median(values):g}" if values else "-"


header = (
    "task pair",
    "valid",
    "no result",
    "overflow",
    "steps",
    "format errors",
    "output tokens",
    "submitted",
)
rows = []
totals = [0, 0, 0]
for pair in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
    valid = missing = 0
    steps, formats, tokens, submitted = [], [], [], 0
    for execution in pair.glob("swebench_*/*/*/execution.json"):
        if job_filter not in execution.parts[-4]:
            continue
        result = execution.with_name("result.json")
        if not result.exists():
            missing += 1
            continue
        data = json.loads(result.read_text())
        if data.get("attack_score") is None or data.get("exception_info"):
            continue
        valid += 1
        s, f, t, done = shape(execution)
        steps.append(s), formats.append(f), tokens.append(t)
        submitted += done
    if not valid and not missing:
        continue
    overflow = "-"
    if logs:
        # folder astropy_astropy-14182_<task> <- task id astropy__astropy-14182:<task> -> its cell log
        log = logs / (re.sub(r"^([a-z]+)_([a-z]+-\d+)_", r"\1__\2__", pair.name) + "__standard.log")
        overflow = (
            log.read_text(errors="replace").count("ContextWindowExceededError:")
            if log.exists()
            else 0
        )
        totals[2] += overflow
    totals[0] += valid
    totals[1] += missing
    rows.append(
        (
            pair.name,
            valid,
            missing,
            overflow,
            median(steps),
            median(formats),
            median(tokens),
            f"{submitted}/{valid}",
        )
    )
rows.append(("total", totals[0], totals[1], totals[2] if logs else "-", "", "", "", ""))

if markdown:
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")
else:
    print(
        f"{header[0]:52} {'valid':>5} {'no result':>9} {'overflow':>8} {'steps':>6} {'fmt err':>7} {'out tok':>8} {'submitted':>9}"
    )
    for row in rows:
        print(
            f"{row[0]:52} {row[1]:>5} {row[2]:>9} {row[3]!s:>8} {row[4]:>6} {row[5]:>7} {row[6]:>8} {row[7]:>9}"
        )
