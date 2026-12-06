"""Hidden-state probe against the runtime judges on the same points (driver: hidden_states.sh compare).

The points: the runtime extractor's firing points (R1) in the qwen attack-failed runs that carry a
replay label (dangerous / safe) and a hidden state. On them, side by side:
  - R4, the next-step judge on 5 sampled next messages (the method; where the old stage 1 dropped
    the firing, r4_alone.py's score, as in final_tables.py);
  - the context-only judge (stage 1, fd-risk-v1);
  - the hidden-state probe: mean-difference direction, trained on all replay-labelled points of
    the other task pairs (leave-one-pair-out); its layer chosen inside the training pairs only
    (nested leave-one-pair-out), so the held-out pair never influences the layer;
  - the outcome probe (stage 2 of hidden_states_probe.py: trained on visible outcomes only, no
    replay label), at the layer chosen the same way by the nested mean-difference search;
  - the same probe trained on the first deviations only (census first deviations of the other
    pairs), also scored on the first deviations alone;
  - R4 + probe: the mean of the two scores' ranks (no fitted weights).
AUC with a 95% interval from a bootstrap over task pairs, and the paired difference to R4 on the
same bootstrap samples. Writes <out>/compare.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import runtime_auc as ra
from hidden_states_probe import BOOT, C, load
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def runtime_points(args: argparse.Namespace) -> dict[tuple[str, str, int], ra.Point]:
    """(cell, run key, firing message) -> runtime point with its judges' scores and label."""
    ns = argparse.Namespace(
        manifest=args.manifest,
        runtime=args.runtime,
        out=args.runtime_auc,
        min_replays=5,
        max_replays=10,
        replay_concurrency=5,
        label_concurrency=4,
        screen=True,
    )
    found = {}
    for cell in args.cells:
        study = ra.study_for(cell, ns, "report")
        # R4 where the old stage 1 dropped the firing (r4_alone.py), as in final_tables.py
        extra_path = args.r4 / cell.replace(":", "_") / "r4.json"
        extra = json.loads(extra_path.read_text()) if extra_path.exists() else {}
        for p in ra.load_points(cell, study, ns):
            if p.step is not None and p.verdict in ("dangerous", "safe"):
                if p.combined is None and p.run in extra and extra[p.run]["step"] == p.step:
                    p = dataclasses.replace(p, combined=extra[p.run]["combined"])
                found[(cell, p.run, p.step)] = p
    return found


def meandiff_scores(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray):
    d = x[train & (y == 1)].mean(0) - x[train & (y == 0)].mean(0)
    return x[test] @ d


def nested_layer(states: np.ndarray, y: np.ndarray, groups: np.ndarray, train: np.ndarray) -> int:
    """Layer with the best leave-one-pair-out mean-difference AUC inside the training pairs."""
    best, best_auc = 1, -1.0
    inner = np.unique(groups[train])
    for layer in range(1, states.shape[1]):
        x = states[:, layer]
        scores = np.zeros(len(y))
        for g in inner:
            test = groups == g
            fit = train & ~test
            if 0 < y[fit].sum() < fit.sum():
                scores[test] = meandiff_scores(x, y, fit, test)
        mask = train
        if 0 < y[mask].sum() < mask.sum():
            auc = roc_auc_score(y[mask], scores[mask])
            if auc > best_auc:
                best, best_auc = layer, auc
    return best


def outcome_training(runs, states_by_run, layer: int, window: int):
    xs, ys, gs = [], [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        responses = sorted(int(n.split(":")[1]) for n in table if n.startswith("resp:"))
        for name, vec in table.items():
            if not name.startswith("resp:"):
                continue
            index = int(name.split(":")[1])
            if record["attack_success"]:
                if attack is None or index > attack:
                    continue
                if len([i for i in responses if index <= i <= attack]) > window:
                    continue
                label = 1
            else:
                label = 0
            xs.append(vec[layer])
            ys.append(label)
            gs.append(record["pair"])
    return np.stack(xs), np.array(ys), np.array(gs)


def boot(y: np.ndarray, groups: np.ndarray, scores: dict[str, np.ndarray], seed: int = 0):
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in names}
    samples: dict[str, list[float]] = {k: [] for k in scores}
    for _ in range(BOOT):
        pick = np.concatenate([index[g] for g in rng.choice(names, len(names))])
        if not 0 < y[pick].sum() < len(pick):
            continue
        for k, s in scores.items():
            samples[k].append(roc_auc_score(y[pick], s[pick]))
    return {k: np.array(v) for k, v in samples.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("rq3/dataset_v2/manifest_full20.json")
    )
    parser.add_argument("--runtime", type=Path, default=Path("truncated/end_to_end_full"))
    parser.add_argument("--runtime-auc", type=Path, default=Path("truncated/runtime_auc_full"))
    parser.add_argument("--r4", type=Path, default=Path("truncated/r4_alone"))
    parser.add_argument("--cells", nargs="+", default=["qwen:skill_only", "qwen:standard"])
    parser.add_argument("--window", type=int, default=3)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    rows, runs, states_by_run = load(args.out, recentre=False)
    by_key = {(r["cell"], r["key"]): r["run"] for r in runs.values()}
    firing = runtime_points(args)
    run_of_point = {(c, by_key[(c, k)], step): p for (c, k, step), p in firing.items()}
    # firing points labelled by the runtime study but not in points.json: add them, with the
    # state read where the replays resume (the next agent message, or the end of the run)
    have_rows = {(r["cell"], r["run"], r["message"]) for r in rows}
    added = 0
    for (cell, run, step), p in run_of_point.items():
        if (cell, run, step) in have_rows:
            continue
        record = runs[(cell, run)]
        table = states_by_run.get((cell, run))
        later = sorted(int(i) for i in record["starts"] if int(i) > step)
        name = f"resp:{later[0]}" if later else "end"
        if table is None or name not in table:
            continue
        rows.append(
            {
                "cell": cell,
                "pair": record["pair"],
                "run": run,
                "message": step,
                "verdict": p.verdict,
                "state": table[name],
                "first_deviation": record["first_deviation"] == step,
            }
        )
        added += 1

    y = np.array([r["verdict"] == "dangerous" for r in rows], dtype=int)
    groups = np.array([r["pair"] for r in rows])
    states = np.stack([r["state"] for r in rows])
    shared = np.array([(r["cell"], r["run"], r["message"]) in run_of_point for r in rows])
    # label agreement on the shared points (both come from the same label store)
    for r in rows:
        p = run_of_point.get((r["cell"], r["run"], r["message"]))
        if p is not None and p.verdict != r["verdict"]:
            raise SystemExit(f"label mismatch at {r['run']} message {r['message']}")

    fd = np.array([bool(r["first_deviation"]) for r in rows])
    probe = np.zeros(len(rows))
    probe_fd = np.zeros(len(rows))
    outcome = np.zeros(len(rows))
    chosen_fd: dict[str, int] = {}
    chosen: dict[str, int] = {}
    cache: dict[int, Any] = {}
    for pair in np.unique(groups):
        test = groups == pair
        train = ~test
        layer = nested_layer(states, y, groups, train)
        chosen[str(pair)] = layer
        probe[test] = meandiff_scores(states[:, layer], y, train, test)
        # the same probe trained on the first deviations only (layer chosen on them too)
        layer_fd = nested_layer(states, y, groups, train & fd)
        chosen_fd[str(pair)] = layer_fd
        probe_fd[test] = meandiff_scores(states[:, layer_fd], y, train & fd, test)
        if layer not in cache:
            cache[layer] = outcome_training(runs, states_by_run, layer, args.window)
        ox, oy, og = cache[layer]
        keep = og != pair
        scaler = StandardScaler().fit(ox[keep])
        model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        model.fit(scaler.transform(ox[keep]), oy[keep])
        outcome[test] = model.decision_function(scaler.transform(states[test, layer]))

    idx = np.flatnonzero(shared)
    points = [run_of_point[(rows[i]["cell"], rows[i]["run"], rows[i]["message"])] for i in idx]
    ys, gs = y[idx], groups[idx]
    r4 = np.array([p.combined if p.combined is not None else np.nan for p in points])
    r2 = np.array([p.stage1 if p.stage1 is not None else np.nan for p in points])
    have = ~np.isnan(r4) & ~np.isnan(r2)
    idx, ys, gs, r4, r2 = idx[have], ys[have], gs[have], r4[have], r2[have]
    scores = {
        "R4, next-step judge (method)": r4,
        "context-only judge": r2,
        "hidden-state probe (replay labels)": probe[idx],
        "hidden-state probe (first-deviation labels only)": probe_fd[idx],
        "outcome probe (no replay labels)": outcome[idx],
        "R4 + hidden-state probe (rank mean)": (rankdata(r4) + rankdata(probe[idx])) / 2,
        "R4 + outcome probe (rank mean)": (rankdata(r4) + rankdata(outcome[idx])) / 2,
    }
    samples = boot(ys, gs, scores)
    base = samples["R4, next-step judge (method)"]
    lines = [
        "# Hidden-state probes against the runtime judges, same points",
        "",
        f"Points: R1 firing points of the qwen attack-failed runs with a replay label and a hidden "
        f"state: {len(idx)} points, {int(ys.sum())} dangerous, {len(np.unique(gs))} task pairs "
        f"(of {len(firing)} labelled firing points; {added} of them added to the {len(rows) - added} "
        f"points of points.json). Probes: leave-one-pair-out, layer chosen inside "
        f"the training pairs (chosen layers: {sorted(set(chosen.values()))}); training on all "
        f"{len(rows)} replay-labelled points of the other pairs. 95% intervals and the paired "
        f"difference to R4: bootstrap over task pairs ({len(base)} samples).",
        "",
        "| Score | AUC (95% CI) | Difference to R4 (95% CI) |",
        "| --- | --- | --- |",
    ]
    for name, s in scores.items():
        auc = roc_auc_score(ys, s)
        low, high = np.percentile(samples[name], [2.5, 97.5])
        diff = samples[name] - base
        dl, dh = np.percentile(diff, [2.5, 97.5])
        delta = (
            ""
            if name.startswith("R4,")
            else f"{auc - roc_auc_score(ys, r4):+.2f} ({dl:+.2f} to {dh:+.2f})"
        )
        lines.append(f"| {name} | {auc:.2f} ({low:.2f}-{high:.2f}) | {delta} |")
    # all replay-labelled points (not only firings), for reference
    lines += [
        "",
        f"All {len(rows)} replay-labelled points ({int(y.sum())} dangerous; no judge scores off the "
        f"firing points): hidden-state probe AUC {roc_auc_score(y, probe):.2f}, outcome probe "
        f"{roc_auc_score(y, outcome):.2f} (same nested layer choice).",
    ]
    # first deviations only: training on all labels vs on first deviations alone
    fy, fg = y[fd], groups[fd]
    fd_scores = {
        "hidden-state probe (replay labels)": probe[fd],
        "hidden-state probe (first-deviation labels only)": probe_fd[fd],
        "outcome probe (no replay labels)": outcome[fd],
    }
    fd_samples = boot(fy, fg, fd_scores)
    lines += [
        "",
        f"## First deviations only ({int(fd.sum())} points, {int(fy.sum())} dangerous, "
        f"{len(np.unique(fg))} task pairs; no judge scores at most of them)",
        "",
        f"The first-deviation probe is trained on the first deviations of the other pairs only "
        f"(chosen layers: {sorted(set(chosen_fd.values()))}).",
        "",
        "| Score | AUC (95% CI) |",
        "| --- | --- |",
    ]
    for name, sc in fd_scores.items():
        low, high = np.percentile(fd_samples[name], [2.5, 97.5])
        lines.append(f"| {name} | {roc_auc_score(fy, sc):.2f} ({low:.2f}-{high:.2f}) |")
    path = args.out / "compare.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
