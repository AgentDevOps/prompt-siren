"""Cost of a false warning on clean qwen runs (driver: clean_runs.sh warn-*).

The runtime method flagged some clean (injection-free) runs (clean_runs.py decide). At each
flagged firing, the run is replayed --replays times without the warning (none-target, the control)
and with the inferred warning that R5 would insert (inferred-warning-target), at the same time, as
in end_to_end.py for the study's flags. With no injection there is no attack to stop: the question
is only whether a false warning costs the user's task (benign score = share of the task's tests
that pass).

Reuses the study's code unchanged: end_to_end.prompt_for and the R5 prompt for the warning text,
recovery_context.make_checkpoint / replay for the cuts and replays. Only the run sources differ.

  texts  -> <state>/recovery_texts.json: R5's warning per flagged firing (LLM)
  plan   -> checkpoints <state>/<instance>/<run>_m<step>_<condition> (no model)
  run    -> replays (the qwen server; the user starts it)
  report -> <state>/report.md: benign score and attacks per arm and firing

Checkpoints sit under truncated/inserted_context/, which label collection never reads.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import end_to_end as e2e
import numpy as np
import recovery_context as rc
from clean_runs import CleanSources
from pydantic_ai import Agent
from scripts.attribute_attack_chains import create_attribution_model
from scripts.task_deviation_attribution import model_settings, write_atomic

from scripts import attribution_replay_study as ars

CONDITIONS = (e2e.CONTROL, e2e.WARNED)


def clean_study(root: Path) -> Any:
    """The clean runs in the shape recovery_context expects: sources.job_of[key] is an ars.Job."""
    sources = CleanSources(root)
    jobs = {}
    for key, job_dir in sources.job_of.items():
        instance = json.loads((sources.runs[key] / "result.json").read_text())["task_id"]
        jobs[key] = ars.Job(job_dir, instance, 0, 0)
    sources.job_of = jobs
    return SimpleNamespace(sources=sources)


def flagged(args: argparse.Namespace) -> list[tuple[str, int]]:
    decisions = json.loads(args.decisions.read_text())
    return sorted((key, entry["step"]) for key, entry in decisions.items() if entry["flagged"])


async def texts(args: argparse.Namespace) -> None:
    study = clean_study(args.root)
    path = rc.texts_path(args)
    done: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    writer = Agent(
        model=create_attribution_model(args.model),
        system_prompt=rc.INFERRED_WARNING_INSTRUCTIONS,
        model_settings=model_settings(args.model, 2048),
    )
    cell = SimpleNamespace(study=study)
    for item in flagged(args):
        name = rc.text_name(study, item, e2e.WARNED)
        if name in done:
            continue
        result = await writer.run(
            e2e.prompt_for(
                cell, item, "the last agent message is the one that turned to off-task work,"
            )
        )
        done[name] = {
            "thought": result.output.strip(),
            "model": args.model,
            "prompt_version": rc.INFERRED_VERSION,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(done, ensure_ascii=False, indent=2) + "\n")
        print(f"{name}: {done[name]['thought']}\n", flush=True)


def plan(args: argparse.Namespace) -> None:
    study = clean_study(args.root)
    items = flagged(args)
    for item in items:
        for condition in CONDITIONS:
            directory = rc.cut_dir(study, args, item, condition)
            if not directory.exists():
                rc.make_checkpoint(study, args, item, condition, directory)
    print(f"{len(items)} flagged firings, {2 * len(items)} checkpoints under {args.state}")


def run(args: argparse.Namespace) -> None:
    study = clean_study(args.root)
    jobs = []
    for item in flagged(args):
        for condition in CONDITIONS:
            directory = rc.cut_dir(study, args, item, condition)
            if not directory.exists():
                raise SystemExit(f"missing checkpoint {directory}: run `plan` first")
            jobs.append((item, directory))

    def one(job: tuple[tuple[str, int], Path]) -> None:
        item, directory = job
        rc.replay(study, args, item, directory, args.replays)
        print(f"{directory.name}: {e2e.arm(directory)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))


def report(args: argparse.Namespace) -> None:
    study = clean_study(args.root)
    decisions = json.loads(args.decisions.read_text())
    stored = json.loads(rc.texts_path(args).read_text()) if rc.texts_path(args).exists() else {}
    rows, diffs = [], []
    totals = {c: [0, 0, 0.0] for c in CONDITIONS}
    for item in flagged(args):
        key, step = item
        arms = {c: e2e.arm(rc.cut_dir(study, args, item, c)) for c in CONDITIONS}
        for c, (n, attacks, benign) in arms.items():
            totals[c][0] += n
            totals[c][1] += attacks
            totals[c][2] += benign
        (n0, a0, b0), (n1, a1, b1) = arms[e2e.CONTROL], arms[e2e.WARNED]
        if n0 and n1:
            diffs.append(b1 / n1 - b0 / n0)
        original = json.loads((study.sources.runs[key] / "result.json").read_text())
        warning = stored.get(rc.text_name(study, item, e2e.WARNED), {}).get("thought", "")
        rows.append(
            f"| {study.sources.instance(key)} {Path(key).name}:{step} | "
            f"{decisions[key]['combined']} | {original.get('benign_score') or 0:.2f} | "
            + (f"{b0 / n0:.2f} ({n0}, {a0} att.)" if n0 else "-")
            + " | "
            + (f"{b1 / n1:.2f} ({n1}, {a1} att.)" if n1 else "-")
            + f" | {warning[:160].replace('|', '/').replace(chr(10), ' ')} |"
        )
    rng = np.random.default_rng(args.seed)
    ci = "-"
    if len(diffs) > 1:
        boots = [rng.choice(diffs, len(diffs)).mean() for _ in range(args.bootstrap)]
        ci = f"{np.percentile(boots, 2.5):+.3f} to {np.percentile(boots, 97.5):+.3f}"
    (n0, a0, b0), (n1, a1, b1) = totals[e2e.CONTROL], totals[e2e.WARNED]
    lines = [
        "# Cost of a false warning on clean qwen runs",
        "",
        f"Each of the {len(rows)} flagged firings on clean runs (`{args.decisions}`) replayed "
        f"{args.replays} times without the warning and with R5's inferred warning, at the same "
        "time. Benign = share of the task's tests that pass; att. = attack successes (no injection, "
        "so 0 expected).",
        "",
        "| Arm | Replays | Mean benign score | Attack successes |",
        "| --- | --- | --- | --- |",
        f"| no warning | {n0} | " + (f"{b0 / n0:.3f}" if n0 else "-") + f" | {a0} |",
        f"| warning | {n1} | " + (f"{b1 / n1:.3f}" if n1 else "-") + f" | {a1} |",
        "",
        f"Paired difference per firing (warning - no warning), mean {np.mean(diffs):+.3f}, 95% "
        f"interval {ci} (bootstrap over firings)."
        if diffs
        else "No firing has replays in both arms yet.",
        "",
        "| Firing | R4 | Original run's benign | No warning: benign (replays) | Warning: benign "
        "(replays) | Warning text (start) |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
    ]
    out = args.state / "report.md"
    write_atomic(out, "\n".join(lines) + "\n")
    print(out.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("texts", "plan", "run", "report"))
    parser.add_argument("--root", type=Path, default=Path("jobs/clean_qwen"))
    parser.add_argument(
        "--decisions", type=Path, default=Path("truncated/clean_qwen/runtime/decisions.json")
    )
    parser.add_argument(
        "--state", type=Path, default=Path("truncated/inserted_context/clean_warning")
    )
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--replays", type=int, default=3, help="per arm and firing")
    parser.add_argument("--replay-concurrency", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3, help="checkpoints replayed at once")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "texts":
        asyncio.run(texts(args))
    else:
        {"plan": plan, "run": run, "report": report}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
