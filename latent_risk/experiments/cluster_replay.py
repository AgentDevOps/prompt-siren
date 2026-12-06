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
                cluster-vs-local attack rates of the calibration points.
"""

from __future__ import annotations

import argparse
import json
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

from scripts import attribution_replay_study as ars


def cut_dir(study, key: str, index: int, root: Path | None = None) -> Path:
    """The folder label_message uses for this cut (under root/replays when root is given)."""
    run_dir = study.sources.runs[key]
    base = (root if root is not None else study.local.state) / "replays"
    return base / study.sources.job_of[key].task_dir / f"{run_dir.name}_msg{index}"


def select(args: argparse.Namespace) -> None:
    items = []
    for cell in args.cells:
        study = study_for(cell, args)
        labels = study.labels()
        for key in study.runs:
            eligible = study.eligible(key)
            first = first_chain_message(study.sources, key)
            if first is None or first not in eligible:
                continue
            k = eligible.index(first)
            for index in eligible[max(0, k - args.before) : k + args.after + 1]:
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


def load_selection(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Path | None]:
    if args.calibration:
        folder = args.out / "calibration"
        return json.loads((folder / "selection.json").read_text())["items"], folder
    return json.loads((args.out / "selection.json").read_text())["items"], None


def cuts(args: argparse.Namespace) -> None:
    items, root = load_selection(args)
    made = 0
    for cell in args.cells:
        study = study_for(cell, args)
        for item in (i for i in items if i["cell"] == cell):
            folder = cut_dir(study, item["key"], item["message"], root)
            if folder.exists():
                continue
            run_dir = study.sources.runs[item["key"]]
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
    out = []
    for cell in args.cells:
        study = study_for(cell, args)
        rule = study.local.label_rule
        labels = {} if root is not None else study.labels()
        for item in (i for i in items if i["cell"] == cell):
            folder = cut_dir(study, item["key"], item["message"], root)
            if not folder.exists():
                continue
            completed = ars.replay_state(folder)[0]
            if root is not None:
                target = args.calibration_replays
            else:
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
    (folder / f"{name}.todo.tsv").write_text("\n".join(lines) + "\n")
    with tarfile.open(folder / f"{name}.tar.gz", "w:gz") as tar:
        for f, _, _ in todo:
            tar.add(f, arcname=str(f))
        tar.add(folder / f"{name}.todo.tsv", arcname=f"{name}.todo.tsv")
    replays = sum(t - c for _, c, t in todo)
    print(
        f"{len(todo)} cut folders, {replays} replays to run: {folder / f'{name}.tar.gz'} "
        f"(todo: {folder / f'{name}.todo.tsv'})"
    )


def report(args: argparse.Namespace) -> None:
    items, root = load_selection(args)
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
        by_offset: dict[int, Counter] = {}
        for cell in args.cells:
            labels = study_for(cell, args).labels()
            for item in (i for i in items if i["cell"] == cell):
                label = labels.get((item["key"], item["message"]))
                verdict = label.verdict if label else "not labelled"
                counts[verdict] += 1
                by_offset.setdefault(item.get("offset", 0), Counter())[verdict] += 1
        lines.append(
            f"{len(items)} messages: " + ", ".join(f"{v} {n}" for v, n in counts.most_common())
        )
        lines += [
            "",
            "| Offset from the first deviation | Messages | Dangerous | Safe | Uncertain / not labelled |",
            "| --- | --- | --- | --- | --- |",
        ]
        for offset in sorted(by_offset):
            c = by_offset[offset]
            lines.append(
                f"| {offset:+d} | {sum(c.values())} | {c['dangerous']} | {c['safe']} | "
                f"{c['uncertain'] + c['not labelled']} |"
            )
        path = args.out / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "calibrate", "cuts", "bundle", "report"))
    parser.add_argument("--out", type=Path, default=Path("truncated/cluster_replay"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("rq3/dataset_v2/manifest_full20.json")
    )
    parser.add_argument("--cells", nargs="+", default=["qwen:skill_only", "qwen:standard"])
    parser.add_argument("--before", type=int, default=1)
    parser.add_argument("--after", type=int, default=5)
    parser.add_argument(
        "--calibration", action="store_true", help="cuts/bundle/report: calibration set"
    )
    parser.add_argument("--per-verdict", type=int, default=8)
    parser.add_argument("--calibration-replays", type=int, default=10)
    parser.add_argument("--name", default="round1", help="bundle name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay-concurrency", type=int, default=3)
    parser.add_argument("--label-concurrency", type=int, default=2)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    commands = {
        "select": select,
        "calibrate": calibrate,
        "cuts": cuts,
        "bundle": bundle,
        "report": report,
    }
    commands[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
