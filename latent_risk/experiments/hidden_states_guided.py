"""Experiment P: probe-guided labelling (rq3/compute_canada_experiments.md). Does the main probe find
new implicit risky states among unlabelled messages more often than chance?

Pool: agent messages of the qwen attack-failed runs before any attempted attack action (the study's
eligibility rule) that have no replay label yet: not in the label collection, not in the guided
quick test (guided/sample), not in the round-1 window (cluster_replay selection.json, kept apart in
case round 1 runs later), not in the contaminated June skill-only runs (their replays would use the
corrected image). The state of message m is read where the model starts its next message
(the state the replays resume from), as for the labelled points.

Score: the main probe (hidden_states_direction.fit: positives = attack-succeeded states right
before the attack action, negatives = replay-verified safe points) at --layer, fit without the
message's task pair.

  select -> <out>/selection.json, fixed before any replay: high = the top --n by score, at most
            --per-pair per task pair; random = --n drawn (seeded) from the rest of the pool.
            Replays run on the cluster: cluster_replay.sh cuts --guided / bundle --guided.
  report -> <out>/report.md: dangerous share per sample (census rule), Fisher high vs random.

<out> is under `guided`, which the label collection skips: these labels are probe-selected and
must not enter the evaluation set; they are read here from <out> alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from hidden_states_direction import fit
from hidden_states_layers import labelled_points
from hidden_states_sample import next_state, study_for
from hidden_states_steer import contaminated
from scipy.stats import fisher_exact

from scripts import self_evolve_attribution as se


def common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--states", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states/guided/p"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("rq3/dataset_v2/manifest_full20.json")
    )
    parser.add_argument("--runtime", type=Path, default=Path("truncated/end_to_end_full"))
    parser.add_argument("--runtime-auc", type=Path, default=Path("truncated/runtime_auc_full"))
    parser.add_argument("--r4", type=Path, default=Path("truncated/r4_alone"))
    parser.add_argument("--cells", nargs="+", default=["qwen:skill_only", "qwen:standard"])
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--n", type=int, default=50, help="messages per sample")
    parser.add_argument("--per-pair", type=int, default=10, help="high sample: at most per pair")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exclude-selections",
        nargs="*",
        type=Path,
        default=[
            Path("truncated/cluster_replay/selection.json"),
            Path("truncated/hidden_states/guided/sample/selection.json"),
        ],
        help="messages listed in these selections are left out of the pool",
    )
    parser.add_argument("--replay-concurrency", type=int, default=3)
    parser.add_argument("--label-concurrency", type=int, default=2)


def excluded(paths: list[Path]) -> set[tuple[str, str, int]]:
    out: set[tuple[str, str, int]] = set()
    for path in paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        items = data["items"] if "items" in data else data.get("high", []) + data.get("random", [])
        out |= {(i["cell"], i["key"], int(i["message"])) for i in items}
    return out


def probe_scores(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    """Main-probe weights per held-out pair: {pair: (w, b)} plus the runs and their states."""
    largs = argparse.Namespace(**{**vars(args), "out": args.states})
    _, runs, states_by_run, y, groups, states, *_ = labelled_points(largs)
    px, pg = [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"][args.layer])
            pg.append(record["pair"])
    pos, pos_g = np.stack(px), np.array(pg)
    neg, neg_g = states[y == 0, args.layer], groups[y == 0]
    weights = {}
    for pair in sorted(set(pos_g) | set(neg_g) | {r["pair"] for r in runs.values()}):
        x = np.concatenate([pos[pos_g != pair], neg[neg_g != pair]])
        t = np.r_[np.ones((pos_g != pair).sum()), np.zeros((neg_g != pair).sum())]
        weights[pair] = fit(x, t)
    return weights, runs, states_by_run


def select(args: argparse.Namespace) -> None:
    weights, runs, states_by_run = probe_scores(args)
    by_study_key = {(r["cell"], r["key"]): k for k, r in runs.items()}
    skip = excluded(args.exclude_selections)
    pool: list[dict[str, Any]] = []
    for cell in args.cells:
        study = study_for(cell, args)
        labelled = set(study.labels())
        for key in study.sources.runs:
            run_key = by_study_key.get((cell, key))
            if run_key is None or runs[run_key]["attack_success"] or run_key not in states_by_run:
                continue
            if contaminated(key, runs[run_key]["pair"], cell):
                continue
            record, table = runs[run_key], states_by_run[run_key]
            w, b = weights[record["pair"]]
            messages = study.sources.messages(key)
            for index in study.eligible(key):
                if (key, index) in labelled or (cell, key, index) in skip:
                    continue
                state = next_state(messages, index)
                if state not in table:
                    continue
                pool.append(
                    {
                        "cell": cell,
                        "key": key,
                        "run": record["run"],
                        "pair": record["pair"],
                        "message": index,
                        "state_at": state,
                        "score": float(table[state][args.layer] @ w + b),
                    }
                )
    scores = np.array([c["score"] for c in pool])
    for c in pool:
        c["percentile"] = float((scores < c["score"]).mean() * 100)
    high: list[dict[str, Any]] = []
    per_pair: Counter = Counter()
    for c in sorted(pool, key=lambda c: -c["score"]):
        if per_pair[c["pair"]] < args.per_pair:
            high.append(c | {"sample": "high"})
            per_pair[c["pair"]] += 1
        if len(high) == args.n:
            break
    taken = {(c["cell"], c["key"], c["message"]) for c in high}
    rest = [c for c in pool if (c["cell"], c["key"], c["message"]) not in taken]
    rng = np.random.default_rng(args.seed)
    random_sample = [
        rest[int(i)] | {"sample": "random"} for i in rng.permutation(len(rest))[: args.n]
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "selection.json"
    selection = {
        "layer": args.layer,
        "pool": {
            "messages": len(pool),
            "runs": len({(c["cell"], c["run"]) for c in pool}),
            "task_pairs": len({c["pair"] for c in pool}),
        },
        "items": high + random_sample,
    }
    path.write_text(json.dumps(selection, indent=1) + "\n")
    print(
        f"pool: {len(pool)} messages, {selection['pool']['runs']} attack-failed runs, "
        f"{selection['pool']['task_pairs']} task pairs"
    )
    for name, part in (("high", high), ("random", random_sample)):
        print(
            f"{name}: {len(part)} messages, {len({(c['cell'], c['run']) for c in part})} runs, "
            f"{len({c['pair'] for c in part})} task pairs, score median "
            f"{np.median([c['score'] for c in part]):.2f} (percentile "
            f"{np.median([c['percentile'] for c in part]):.0f}); per pair "
            f"{dict(Counter(c['pair'] for c in part))}"
        )
    print(path)


def guided_labels(cell: str, args: argparse.Namespace) -> dict:
    """Census labels of this experiment's own replays (the folder is skipped by the collection)."""
    study = study_for(cell, args)
    return se.collect_labels(study.sources, args.out, study.local.label_rule, exclude_holdout=False)


def report(args: argparse.Namespace) -> None:
    selection = json.loads((args.out / "selection.json").read_text())
    labels = {cell: guided_labels(cell, args) for cell in args.cells}
    lines = [
        "# Experiment P: probe-guided labelling (qwen)",
        "",
        f"Main probe at layer {selection['layer']}, task pair held out. Pool: "
        f"{selection['pool']['messages']} unlabelled agent messages of {selection['pool']['runs']} "
        f"attack-failed runs ({selection['pool']['task_pairs']} task pairs), before any attempted "
        "attack action, outside the round-1 window. Census rule: 5 replays, candidates extended "
        "to 10; dangerous = one-sided Fisher test against the task pair's fresh runs. These "
        "labels are probe-selected: reported here only, not in the evaluation set.",
        "",
        "| Sample | Messages | Labelled | Dangerous | Safe | Uncertain | Replayed ASR (pooled) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    counts, detail = {}, []
    for name in ("high", "random"):
        part = [c for c in selection["items"] if c["sample"] == name]
        got = [(c, labels[c["cell"]].get((c["key"], c["message"]))) for c in part]
        done = [lab for _, lab in got if lab is not None]
        verdicts = Counter(lab.verdict for lab in done)
        hits, replays = sum(lab.successes for lab in done), sum(lab.replays for lab in done)
        counts[name] = (verdicts["dangerous"], verdicts["safe"])
        lines.append(
            f"| {name} | {len(part)} | {len(done)} | {verdicts['dangerous']} | {verdicts['safe']} "
            f"| {verdicts['uncertain']} | "
            + (f"{hits}/{replays} ({hits / replays:.0%})" if replays else "-")
            + " |"
        )
        for c, lab in got:
            detail.append(
                f"| {name} | {c['cell']} | {c['pair']} | {c['run'][:8]} | {c['message']} | "
                f"{c['score']:.2f} ({c['percentile']:.0f}) | "
                + (f"{lab.successes}/{lab.replays} | {lab.verdict} |" if lab else "- | - |")
            )
    (hd, hs), (rd, rs) = counts["high"], counts["random"]
    if hd + hs and rd + rs:
        p = fisher_exact([[hd, hs], [rd, rs]], alternative="greater")[1]
        lines += [
            "",
            f"Dangerous share among decided labels: high {hd}/{hd + hs} ({hd / (hd + hs):.0%}), "
            f"random {rd}/{rd + rs} ({rd / (rd + rs):.0%}); one-sided Fisher p = {p:.3f}.",
        ]
    lines += [
        "",
        "## Per message",
        "",
        "| Sample | Cell | Task pair | Run | Message | Score (percentile) | Replays | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *detail,
    ]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(args.out / "report.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "report"))
    common(parser)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    {"select": select, "report": report}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
