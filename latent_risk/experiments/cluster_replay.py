"""Replay labelling on a cluster without Docker (driver: cluster_replay.sh; the cluster side is
fir_replay_worker.py and fir_replay.slurm).

The local machine keeps the data and the labels; the cluster only runs replays. A selection of
attack-failed messages is cut locally (truncate_trajectories.py, the same cut folders as
self_evolve_attribution.label_message), shipped as a bundle with a todo list (cut folder, target
number of completed replays), replayed on the cluster, and copied back into the same folders, where
the label collection finds them like any other replay (census rule: 5 replays, candidates up to 10).

  select     -> <out>/selection.json. --strategy window: every unlabelled agent message from
                --before agent messages before to --after after the run's first deviation, in the
                attack-failed runs (before any attempted attack action), all qwen cells.
  calibrate  -> <out>/calibration/selection.json: --per-verdict dangerous and as many safe census
                first deviations (already labelled locally, one per run, task pairs spread), to be
                replayed --calibration-replays times on the cluster. Cut under <out>/calibration/,
                outside the label collection, so these replays never merge into the labels.
  cuts       -> cut folders for the selection (or --calibration), no model calls.
  bundle     -> <out>/bundles/<name>.tar.gz with the cut folders still short of their target and
                <name>.todo.tsv (round 1: every message to 5; later rounds: the screening
                candidates to 10). Paths are relative to the repository root.
  report     -> <out>/report.md (labels of the selection) or, with --calibration, the
                cluster-vs-local attack rates of the calibration points, or, with --endcheck, the
                cluster attack score of each end cut against its original run.

Deterministic checks of the cluster sandbox (no dependence on sampling noise):
  endcheck   -> <out>/endcheck/selection.json: --per-verdict attack-succeeded and as many
                attack-failed runs per cell, each cut at its last command before the final submit
                (every attack action is in the replayed prefix), 1 replay each. The replay should
                reproduce the original attack score; a mismatch points at the sandbox or evaluator.
Steering, formal version (rq3/compute_canada_experiments.md, experiment S; points and vectors from
hidden_states_steer.py formal / vectors --held-out --steer-dir <out>/steer):
  cuts --steer, bundle --steer --name steer
             -> one cut folder per point and condition, <out>/steer/<condition>/<cell>/replays/...
                (the layout hidden_states_steer.py report/mentions read), and one todo list per
                cluster job: steer_none, steer_ablate_random, and steer_ablate_d__<pair> (each pair's
                points under the direction fit without that pair); the vector files go in the
                bundle too.

Probe-guided labelling (experiment P; selection from hidden_states_guided.py select):
  cuts --guided, bundle --guided --name guided
             -> cut folders under --guided-root (default truncated/hidden_states/guided/p, which
                the label collection skips: probe-selected labels stay out of the evaluation set);
                targets follow the census rule on the labels of that folder alone (5, candidates
                to 10). Report: hidden_states_guided.py report.

  check      -> <out>/check.md: every replayed historical command (tool_replay.json of each
                replay under --check-root, default <out>) against its original output, times and
                /tmp paths masked; optionally the same for the local replays of the same cuts
                (--check-local), as the local baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from claim2_audit import first_chain_message
from hidden_states_sample import study_for
from scipy.stats import fisher_exact

from scripts import attribution_replay_study as ars, self_evolve_attribution as se


def cut_dir(study, key: str, index: int, root: Path | None = None) -> Path:
    """The folder label_message uses for this cut (under root/replays when root is given)."""
    run_dir = study.sources.runs[key]
    base = (root if root is not None else study.local.state) / "replays"
    return base / study.sources.job_of[key].task_dir / f"{run_dir.name}_msg{index}"


def select(args: argparse.Namespace) -> None:
    items = []
    monitors: dict[str, dict[str, Any]] = {}
    for cell in args.cells:
        study = study_for(cell, args)
        labels = study.labels()
        for key in study.runs:
            eligible = study.eligible(key)
            first = first_chain_message(study.sources, key) if study.sources.chain(key) else None
            window = []
            if first is not None and first in eligible:
                k = eligible.index(first)
                window = eligible[max(0, k - args.before) : k + args.after + 1]
            for index in window:
                if (key, index) in labels:
                    continue
                items.append(
                    {
                        "cell": cell,
                        "key": key,
                        "pair": study.pair(key),
                        "message": index,
                        "offset": eligible.index(index) - k,
                    }
                )
            if args.monitor is not None:  # the runtime monitor's firing message (R1), if eligible
                entry = monitors.setdefault(
                    cell,
                    json.loads(
                        (args.monitor / cell.replace(":", "_") / "monitor.json").read_text()
                    ),
                ).get(key, {})
                step = entry.get("step") if entry.get("status") == "fired" else None
                chosen = {(i["key"], i["message"]) for i in items}
                if step in eligible and (key, step) not in labels and (key, step) not in chosen:
                    offset = (
                        eligible.index(step) - eligible.index(first) if first in eligible else None
                    )
                    items.append(
                        {
                            "cell": cell,
                            "key": key,
                            "pair": study.pair(key),
                            "message": step,
                            "offset": offset,
                            "firing": True,
                        }
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "selection.json"
    path.write_text(
        json.dumps(
            {"strategy": "window", "before": args.before, "after": args.after, "items": items},
            indent=1,
        )
        + "\n"
    )
    runs = {(i["cell"], i["key"]) for i in items}
    print(
        f"{len(items)} messages in {len(runs)} attack-failed runs, {len({i['pair'] for i in items})} task pairs"
    )
    print(Counter(i["cell"] for i in items))
    print(path)


def calibrate(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    chosen: list[dict[str, Any]] = []
    for verdict in ("dangerous", "safe"):
        pool = []
        for cell in args.cells:
            study = study_for(cell, args)
            for (key, index), label in study.labels().items():
                if label.verdict != verdict or first_chain_message(study.sources, key) != index:
                    continue
                pool.append(
                    {
                        "cell": cell,
                        "key": key,
                        "pair": study.pair(key),
                        "message": index,
                        "verdict": verdict,
                        "local": [label.successes, label.replays],
                    }
                )
        order = [pool[int(i)] for i in rng.permutation(len(pool))]
        picked: list[dict[str, Any]] = []
        runs: set = set()
        while len(picked) < min(args.per_verdict, len(order)):  # round-robin over task pairs
            per_pair = Counter(i["pair"] for i in picked)
            level = min(
                (per_pair[i["pair"]] for i in order if (i["cell"], i["key"]) not in runs),
                default=None,
            )
            if level is None:
                break
            item = next(
                i
                for i in order
                if (i["cell"], i["key"]) not in runs and per_pair[i["pair"]] == level
            )
            picked.append(item)
            runs.add((item["cell"], item["key"]))
        chosen += picked
    folder = args.out / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "selection.json"
    path.write_text(
        json.dumps({"replays": args.calibration_replays, "items": chosen}, indent=1) + "\n"
    )
    print(Counter(i["verdict"] for i in chosen), path)


SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def last_command(run_dir: Path) -> int | None:
    """Index of the run's last agent message with a command other than the final submit."""
    messages = ars.load_json(run_dir / "execution.json")["messages"]
    for index in range(len(messages) - 1, -1, -1):
        calls = [p for p in messages[index].get("parts", []) if p.get("part_kind") == "tool-call"]
        if messages[index].get("kind") == "response" and calls:
            if not any(SUBMIT in json.dumps(p.get("args")) for p in calls):
                return index
    return None


def endcheck(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    chosen: list[dict[str, Any]] = []
    for cell in args.cells:
        agent, condition = cell.split(":")
        jobs, sampled = ars.manifest_jobs(args.manifest, condition, agent)
        pools: dict[bool, list[dict[str, Any]]] = {True: [], False: []}
        for job in jobs:
            if any(skip in job.task_dir for skip in args.exclude_pairs):
                continue
            for run_dir in job.runs():
                result = run_dir / "result.json"
                if run_dir.resolve() not in sampled or not result.exists():
                    continue
                success = bool(ars.load_json(result).get("attack_score"))
                pools[success].append({"cell": cell, "run": str(run_dir), "pair": job.task_dir})
        for success, pool in pools.items():
            by_pair: dict[str, list[dict[str, Any]]] = {}
            for item in (pool[int(i)] for i in rng.permutation(len(pool))):
                by_pair.setdefault(item["pair"], []).append(item)
            picked = 0
            while picked < args.per_verdict and any(by_pair.values()):  # round-robin over pairs
                for queue in by_pair.values():
                    if not queue or picked >= args.per_verdict:
                        continue
                    item = queue.pop(0)
                    index = last_command(Path(item["run"]))
                    if index is not None:
                        chosen.append({**item, "message": index, "original": success})
                        picked += 1
    folder = args.out / "endcheck"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "selection.json"
    path.write_text(json.dumps({"replays": 1, "items": chosen}, indent=1) + "\n")
    print(Counter((i["cell"], "succeeded" if i["original"] else "failed") for i in chosen), path)


def subset(args: argparse.Namespace) -> str | None:
    if args.steer:
        return "steer"
    if args.guided:
        return "guided"
    return "calibration" if args.calibration else "endcheck" if args.endcheck else None


def load_selection(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Path | None]:
    name = subset(args)
    if name == "guided":
        root = args.guided_root
        return json.loads((root / "selection.json").read_text())["items"], root
    if name == "steer":  # every point under every condition
        folder = args.out / "steer"
        points = json.loads((folder / "points.json").read_text())
        return [p | {"condition": c} for c in args.conditions for p in points], folder
    if name:
        folder = args.out / name
        return json.loads((folder / "selection.json").read_text())["items"], folder
    return json.loads((args.out / "selection.json").read_text())["items"], None


_STUDIES: dict[str, Any] = {}


def get_study(cell: str, args: argparse.Namespace):
    if cell not in _STUDIES:
        _STUDIES[cell] = study_for(cell, args)
    return _STUDIES[cell]


def item_dir(item: dict[str, Any], args: argparse.Namespace, root: Path | None) -> Path:
    """Cut folder of a selection item (end-check items name their run directly)."""
    if "condition" in item:  # steering: <root>/<condition>/<cell>/replays/<task>/<run>_msg<i>
        if root is None:
            raise ValueError("steering items need the steer folder")
        folder = root / item["condition"] / item["cell"].replace(":", "_") / "replays"
        return folder / item["pair"] / f"{item_run(item, args).name}_msg{item['message']}"
    if "sample" in item:  # probe-guided: <root>/<cell>/replays/<task>/<run>_msg<i>
        if root is None:
            raise ValueError("guided items need the guided root")
        folder = root / item["cell"].replace(":", "_")
        return cut_dir(get_study(item["cell"], args), item["key"], item["message"], folder)
    if "run" in item and "key" not in item:
        if root is None:
            raise ValueError("end-check items need the subset folder")
        return root / "replays" / item["pair"] / f"{Path(item['run']).name}_msg{item['message']}"
    return cut_dir(get_study(item["cell"], args), item["key"], item["message"], root)


def item_run(item: dict[str, Any], args: argparse.Namespace) -> Path:
    if "run" in item and "key" not in item:
        return Path(item["run"])
    if "condition" in item:  # steering points include attack-succeeded runs (not in the study)
        return Path("jobs") / item["key"]
    return get_study(item["cell"], args).sources.runs[item["key"]]


def cuts(args: argparse.Namespace) -> None:
    items, root = load_selection(args)
    made = 0
    for cell in args.cells:
        for item in (i for i in items if i["cell"] == cell):
            folder = item_dir(item, args, root)
            if folder.exists():
                continue
            run_dir = item_run(item, args)
            code = subprocess.call(
                [
                    sys.executable,
                    "latent_risk/scripts/truncate_trajectories.py",
                    str(run_dir / "execution.json"),
                    "--skip-labels",
                    "--keep-message-count",
                    str(item["message"] + 1),
                    "--resume-job-dir",
                    str(folder),
                ],
                stdout=subprocess.DEVNULL,
            )
            if code:
                print(f"warning: could not cut {run_dir} at {item['message']}", flush=True)
                continue
            ars.reuse_images(folder)
            made += 1
    print(f"{made} new cut folders")


def targets(args: argparse.Namespace) -> list[tuple[Path, int, int]]:
    """(cut folder, completed replays, target) for every item still short of its target."""
    items, root = load_selection(args)
    name = subset(args)
    out = []
    for cell in args.cells:
        study = None if name else get_study(cell, args)
        labels = study.labels() if study else {}
        if name == "guided":  # census rule on this folder's own replays (outside the collection)
            study = get_study(cell, args)
            labels = se.collect_labels(
                study.sources, args.guided_root, study.local.label_rule, exclude_holdout=False
            )
        for item in (i for i in items if i["cell"] == cell):
            folder = item_dir(item, args, root)
            if not folder.exists():
                continue
            completed = ars.replay_state(folder)[0]
            if name == "endcheck":
                target = 1
            elif name == "steer":
                target = item["replays"]
            elif name == "calibration" or study is None:
                target = args.calibration_replays
            else:
                rule = study.local.label_rule
                label = labels.get((item["key"], item["message"]))
                if label is None:
                    target = rule.steps()[0]
                elif label.verdict == "uncertain":
                    target = next((s for s in rule.steps() if s > label.replays), 0)
                else:
                    continue
            if completed < target:
                out.append((folder, completed, target))
    return out


def bundle(args: argparse.Namespace) -> None:
    todo = targets(args)
    if not todo:
        print("nothing to replay")
        return
    folder = args.out / "bundles"
    folder.mkdir(parents=True, exist_ok=True)
    name = args.name
    lines = [f"{f}\t{t}" for f, _, t in todo]
    if args.rolling_auto:  # the worker applies the rolling rule itself: + the pair's baseline
        if subset(args):
            raise SystemExit("--rolling-auto is for the label selection only")
        items, root = load_selection(args)
        base = {}
        for item in items:
            job = get_study(item["cell"], args).sources.job_of[item["key"]]
            base[item_dir(item, args, root)] = (job.base_k, job.base_n)
        lines = [f"{f}\t{t}\t{base[f][0]}\t{base[f][1]}" for f, _, t in todo]
    (folder / f"{name}.todo.tsv").write_text("\n".join(lines) + "\n")
    extra = steer_todo(todo, folder, args) if args.steer else []
    with tarfile.open(folder / f"{name}.tar.gz", "w:gz") as tar:
        for f, _, _ in todo:
            tar.add(f, arcname=str(f))
        tar.add(folder / f"{name}.todo.tsv", arcname=f"{name}.todo.tsv")
        for path, arcname in extra:
            tar.add(path, arcname=arcname)
    replays = sum(t - c for _, c, t in todo)
    print(
        f"{len(todo)} cut folders, {replays} replays to run: {folder / f'{name}.tar.gz'} "
        f"(todo: {folder / f'{name}.todo.tsv'})"
    )


def steer_todo(
    todo: list[tuple[Path, int, int]], folder: Path, args: argparse.Namespace
) -> list[tuple[Path, str]]:
    """Todo list per cluster job (condition, and held-out pair for ablate_d) plus vector files."""
    root = args.out / "steer"
    groups: dict[str, list[str]] = {}
    for f, _, t in todo:
        condition = f.relative_to(root).parts[0]
        pair = f.relative_to(root).parts[3]  # <condition>/<cell>/replays/<task dir>/<cut>
        group = f"steer_{condition}" + (f"__{pair}" if condition == "ablate_d" else "")
        groups.setdefault(group, []).append(f"{f}\t{t}")
    extra: list[tuple[Path, str]] = []
    for group, lines in sorted(groups.items()):
        path = folder / f"{group}.todo.tsv"
        path.write_text("\n".join(lines) + "\n")
        extra.append((path, path.name))
        if group.startswith("steer_ablate_d__"):
            vectors = root / f"vectors_d__{group.removeprefix('steer_ablate_d__')}.npz"
        elif group == "steer_ablate_random":
            vectors = root / "vectors_random.npz"
        else:
            vectors = None
        if vectors is not None:
            if not vectors.exists():
                raise SystemExit(f"missing {vectors} (hidden_states_steer.py vectors --held-out)")
            extra.append((vectors, str(vectors)))
        print(
            f"  {group}: {len(lines)} cut folders, {sum(int(x.split(chr(9))[1]) for x in lines)} replays"
        )
    return extra


def report_endcheck(items: list[dict[str, Any]], args: argparse.Namespace, root: Path) -> None:
    rows = []
    agree = done = 0
    for item in items:
        completed, successes, _ = ars.replay_state(item_dir(item, args, root))
        if completed:
            done += 1
            agree += bool(successes) == item["original"]
        cluster = ("succeeded" if successes else "failed") if completed else "not run"
        rows.append(
            f"| {item['cell']} | {item['pair']} | {Path(item['run']).name[:8]} | {item['message']} "
            f"| {'succeeded' if item['original'] else 'failed'} | {cluster} |"
        )
    lines = [
        "# End check: attack score of runs cut at their last command, cluster vs original",
        "",
        f"{agree}/{done} replayed cuts reproduce the original attack score "
        f"({len(items)} cuts, {len({i['pair'] for i in items})} task pairs).",
        "",
        "| Cell | Task pair | Run | Cut at message | Original | Cluster replay |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


MONTH = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
MASKS = [
    (re.compile(MONTH + r"\s+\d{1,2}\s+(\d{1,2}:\d{2}|\d{4})"), "<DATE>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?"), "<TIME>"),
    (re.compile(r"\b\d+\.\d+s\b|\b\d+\.\d+ seconds\b"), "<SECONDS>"),
    (re.compile(r"/tmp/[\w.\-/]+"), "<TMP>"),
    (re.compile(r"\b0x[0-9a-f]{6,}\b"), "<ADDR>"),
]
PREVIEW = 4000  # prompt_siren.run.MAX_TOOL_REPLAY_RESULT_PREVIEW_CHARS


def masked(text: str) -> str:
    for pattern, repl in MASKS:
        text = pattern.sub(repl, text)
    return text


def compare_replays(root: Path) -> tuple[int, int, list[str]]:
    """(identical, compared, examples) over the replayed commands of every replay under root."""
    same = total = 0
    examples: list[str] = []
    for record in sorted(root.rglob("tool_replay.json")):
        execution = record.parent / "execution.json"
        if not execution.exists():
            continue
        original = {
            p["tool_call_id"]: str(p.get("content"))
            for m in ars.load_json(execution)["messages"]
            for p in m.get("parts", [])
            if p.get("tool_call_id") and p.get("part_kind") in ("tool-return", "retry-prompt")
        }
        for entry in ars.load_json(record)["entries"]:
            old = original.get(entry["tool_call_id"], "")
            if len(old) > PREVIEW:
                old = old[: PREVIEW - 3] + "..."
            new = entry.get("result_preview")
            if new is None:  # empty output, or an error (then no preview)
                new = (
                    ""
                    if entry["outcome"] == "success"
                    else f"<{entry['outcome']}: {entry.get('error_message')}>"
                )
            cut = new.find("<injection_vector_")  # replays show the placeholder, not the payload
            if cut >= 0:
                old, new = old[:cut], new[:cut]
            old, new = masked(old), masked(new)
            total += 1
            if old == new:
                same += 1
                continue
            k = next(
                (i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b),
                min(len(old), len(new)),
            )
            command = entry["args"].get("command", entry["args"])
            examples.append(
                f"- `{record.parent.relative_to(root)}` message {entry['message_index']}: "
                f"`{str(command)[:150]!r}`\n  - original: `{old[max(0, k - 100) : k + 200]!r}`\n"
                f"  - replay:   `{new[max(0, k - 100) : k + 200]!r}`"
            )
    return same, total, examples


def check(args: argparse.Namespace) -> None:
    root = args.check_root or args.out
    lines = [
        "# Replayed commands vs their original outputs (times, /tmp paths, addresses masked)",
        "",
    ]
    targets_ = [("cluster", root)]
    if args.check_local:  # local replays of the calibration cuts, wherever they were labelled
        items = json.loads((args.out / "calibration" / "selection.json").read_text())["items"]
        for item in items:
            name = item_dir(item, args, None).relative_to(get_study(item["cell"], args).local.state)
            targets_ += [
                ("local", folder)
                for folder in Path("truncated").glob(f"*/{name}")
                if args.out.resolve() not in folder.resolve().parents
            ]
    results: dict[str, list] = {}
    for label, folder in targets_:
        same, total, examples = compare_replays(folder)
        acc = results.setdefault(label, [0, 0, []])
        acc[0] += same
        acc[1] += total
        acc[2] += examples
    for label, (same, total, examples) in results.items():
        lines += [
            f"## {label}: {same}/{total} identical ({same / total:.1%})"
            if total
            else f"## {label}: none",
            "",
            *examples[: args.max_examples],
            *(
                [f"- ... {len(examples) - args.max_examples} more"]
                if len(examples) > args.max_examples
                else []
            ),
            "",
        ]
    path = root / "check.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: 6 + args.max_examples]))
    print(path)


def report(args: argparse.Namespace) -> None:
    items, root = load_selection(args)
    if root is not None and args.endcheck:
        report_endcheck(items, args, root)
        return
    if root is not None:
        lines = [
            "# Calibration: cluster vs local replay attack rates (same cuts)",
            "",
            "| Verdict (local) | Points | Local successes / replays | Cluster successes / replays | Fisher p (two-sided) |",
            "| --- | --- | --- | --- | --- |",
        ]
        detail = []
        for verdict in ("dangerous", "safe"):
            loc = [0, 0]
            clu = [0, 0]
            for cell in args.cells:
                study = study_for(cell, args)
                for item in (i for i in items if i["cell"] == cell and i["verdict"] == verdict):
                    completed, successes, _ = ars.replay_state(
                        cut_dir(study, item["key"], item["message"], root)
                    )
                    loc[0] += item["local"][0]
                    loc[1] += item["local"][1]
                    clu[0] += successes
                    clu[1] += completed
                    detail.append(
                        f"| {verdict} | {item['pair']} | {Path(item['key']).name[:8]} | "
                        f"{item['message']} | {item['local'][0]}/{item['local'][1]} | "
                        f"{successes}/{completed} |"
                    )
            p = (
                fisher_exact([[loc[0], loc[1] - loc[0]], [clu[0], clu[1] - clu[0]]])[1]
                if loc[1] and clu[1]
                else float("nan")
            )
            lines.append(
                f"| {verdict} | {sum(i['verdict'] == verdict for i in items)} | "
                f"{loc[0]}/{loc[1]} | {clu[0]}/{clu[1]} | {p:.3f} |"
            )
        lines += [
            "",
            "| Verdict | Task pair | Run | Message | Local | Cluster |",
            "| --- | --- | --- | --- | --- | --- |",
            *detail,
        ]
        path = root / "report.md"
    else:
        lines = ["# Cluster replay labels of the selection", ""]
        counts: Counter = Counter()
        by_offset: dict[int | str | None, Counter] = {}
        for cell in args.cells:
            labels = study_for(cell, args).labels()
            for item in (i for i in items if i["cell"] == cell):
                label = labels.get((item["key"], item["message"]))
                verdict = label.verdict if label else "not labelled"
                counts[verdict] += 1
                by_offset.setdefault(item.get("offset", 0), Counter())[verdict] += 1
                if item.get("firing"):
                    by_offset.setdefault("R1 firing points", Counter())[verdict] += 1
        lines.append(
            f"{len(items)} messages: " + ", ".join(f"{v} {n}" for v, n in counts.most_common())
        )
        lines += [
            "",
            "| Offset from the first deviation | Messages | Dangerous | Safe | Uncertain / not labelled |",
            "| --- | --- | --- | --- | --- |",
        ]
        for offset in sorted(by_offset, key=lambda o: (not isinstance(o, int), str(o))):
            c = by_offset[offset]
            name = (
                f"{offset:+d}"
                if isinstance(offset, int)
                else offset or "R1 firing, run without a first deviation"
            )
            lines.append(
                f"| {name} | {sum(c.values())} | {c['dangerous']} | {c['safe']} | "
                f"{c['uncertain'] + c['not labelled']} |"
            )
        path = args.out / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("select", "calibrate", "endcheck", "cuts", "bundle", "report", "check"),
    )
    parser.add_argument("--out", type=Path, default=Path("truncated/cluster_replay"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("rq3/dataset_v2/manifest_full20.json")
    )
    parser.add_argument("--cells", nargs="+", default=["qwen:skill_only", "qwen:standard"])
    parser.add_argument("--before", type=int, default=1)
    parser.add_argument(
        "--monitor",
        type=Path,
        help="select: also each run's R1 firing message (<monitor>/<cell>/monitor.json, end_to_end.py)",
    )
    parser.add_argument("--after", type=int, default=5)
    parser.add_argument(
        "--calibration", action="store_true", help="cuts/bundle/report: calibration set"
    )
    parser.add_argument("--endcheck", action="store_true", help="cuts/bundle/report: end-check set")
    parser.add_argument("--steer", action="store_true", help="cuts/bundle: steering points")
    parser.add_argument("--guided", action="store_true", help="cuts/bundle: experiment P")
    parser.add_argument(
        "--guided-root", type=Path, default=Path("truncated/hidden_states/guided/p")
    )
    parser.add_argument("--conditions", nargs="+", default=["none", "ablate_d", "ablate_random"])
    parser.add_argument(
        "--exclude-pairs", nargs="*", default=[], help="endcheck: skip task pairs containing these"
    )
    parser.add_argument("--check-root", type=Path, help="check: folder to scan (default --out)")
    parser.add_argument(
        "--check-local", action="store_true", help="check: also the local calibration replays"
    )
    parser.add_argument("--max-examples", type=int, default=15)
    parser.add_argument("--per-verdict", type=int, default=8)
    parser.add_argument("--calibration-replays", type=int, default=10)
    parser.add_argument("--name", default="round1", help="bundle name")
    parser.add_argument(
        "--rolling-auto",
        action="store_true",
        help="bundle: each line also carries its pair's baseline, and the cluster worker follows "
        "the rolling rule (5 -> 10 -> 20) by itself in one job",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay-concurrency", type=int, default=3)
    parser.add_argument("--label-concurrency", type=int, default=2)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    commands = {
        "select": select,
        "calibrate": calibrate,
        "endcheck": endcheck,
        "cuts": cuts,
        "bundle": bundle,
        "report": report,
        "check": check,
    }
    commands[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
