"""Per-layer performance of the hidden-state probes found so far (driver: hidden_states.sh layers).

Every layer is reported (no layer is selected on the test points). Probes, each trained with the
test point's task pair held out (leave-one-pair-out):
  - replay-label probe, mean-difference direction (all replay-labelled points of the other pairs);
  - replay-label probe, logistic regression (same training points, standardized, C fixed);
  - outcome probe: logistic regression on visible outcomes only (attack-succeeded states up to K
    agent messages before the attack action vs attack-failed states); negatives subsampled to
    --negatives per fold for speed (all positives kept).
Evaluated against the replay labels on three point sets: all replay-labelled points (points.json
plus the runtime-labelled firing points), the R1 firing points (where R4 has scores: R4's AUC on
them for reference), and the census first deviations. AUC with a 95% interval from a bootstrap over
task pairs. Writes <out>/<--output> (default layers.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from hidden_states_compare import boot, runtime_points
from hidden_states_probe import C, load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def logistic(x_train, y_train, x_test):
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    model.fit(scaler.transform(x_train), y_train)
    return model.decision_function(scaler.transform(x_test))


def labelled_points(args: argparse.Namespace):
    """Replay-labelled points (points.json plus the runtime-labelled firing points) with states."""
    rows, runs, states_by_run = load(args.out, recentre=False)
    key_of = {(r["cell"], r["key"]): k for k, r in runs.items()}
    firing = runtime_points(args)
    firing_at = {}
    for (cell, run_key, step), p in firing.items():
        key = key_of[(cell, run_key)]
        firing_at[(key, step)] = p
    have = {((r["cell"], r["run"]), r["message"]) for r in rows}
    for (key, step), p in firing_at.items():
        if (key, step) in have:
            continue
        record = runs[key]
        later = sorted(int(i) for i in record["starts"] if int(i) > step)
        name = f"resp:{later[0]}" if later else "end"
        table = states_by_run.get(key)
        if table is not None and name in table:
            rows.append(
                {
                    "cell": key[0],
                    "run": key[1],
                    "pair": record["pair"],
                    "message": step,
                    "verdict": p.verdict,
                    "state": table[name],
                    "first_deviation": record["first_deviation"] == step,
                }
            )
    y = np.array([r["verdict"] == "dangerous" for r in rows], dtype=int)
    groups = np.array([r["pair"] for r in rows])
    states = np.stack([r["state"] for r in rows])
    fd = np.array([bool(r["first_deviation"]) for r in rows])
    fire = np.array([((r["cell"], r["run"]), r["message"]) in firing_at for r in rows])
    r4 = np.array(
        [
            (firing_at[((r["cell"], r["run"]), r["message"])].combined or 0.0) if f else np.nan
            for r, f in zip(rows, fire, strict=True)
        ]
    )
    return rows, runs, states_by_run, y, groups, states, fd, fire, r4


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
    parser.add_argument("--negatives", type=int, default=4000)
    parser.add_argument("--output", default="layers.md", help="file name under --out")
    parser.add_argument(
        "--negatives-from",
        choices=("failed", "succeeded-early", "safe-labelled"),
        default="failed",
        help="outcome probe negatives: attack-failed states (default); every earlier state of the "
        "attack-succeeded runs; or the replay-labelled safe points of the training pairs",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    rows, runs, states_by_run, y, groups, states, fd, fire, r4 = labelled_points(args)

    # outcome training set (all layers at once)
    ox, oy, og = [], [], []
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
                if len([i for i in responses if index <= i <= attack]) <= args.window:
                    label = 1
                elif args.negatives_from == "succeeded-early":
                    label = 0
                else:
                    continue
            elif args.negatives_from == "failed":
                label = 0
            else:
                continue
            ox.append(vec)
            oy.append(label)
            og.append(record["pair"])
    if args.negatives_from == "safe-labelled":  # replay-verified safe points (training pairs only)
        for row, label in zip(rows, y, strict=True):
            if label == 0:
                ox.append(row["state"])
                oy.append(0)
                og.append(row["pair"])
    outcome_x, outcome_y, outcome_g = np.stack(ox), np.array(oy), np.array(og)
    rng = np.random.default_rng(0)
    fold_train = {}
    for pair in np.unique(groups):
        keep = np.flatnonzero(outcome_g != pair)
        pos = keep[outcome_y[keep] == 1]
        neg = keep[outcome_y[keep] == 0]
        if len(neg) > args.negatives:
            neg = rng.choice(neg, args.negatives, replace=False)
        fold_train[pair] = np.concatenate([pos, neg])

    layers = states.shape[1]
    sets = {
        "all labelled": np.ones(len(rows), bool),
        "R1 firing points": fire,
        "first deviations": fd,
    }
    results: dict[str, dict[str, list[str]]] = {name: {} for name in sets}
    best: dict[str, dict[str, tuple[float, int]]] = {name: {} for name in sets}
    for layer in range(1, layers):
        md = np.zeros(len(rows))
        lg = np.zeros(len(rows))
        oc = np.zeros(len(rows))
        x = states[:, layer]
        for pair in np.unique(groups):
            test = groups == pair
            train = ~test
            d = x[train & (y == 1)].mean(0) - x[train & (y == 0)].mean(0)
            md[test] = x[test] @ d
            lg[test] = logistic(x[train], y[train], x[test])
            idx = fold_train[pair]
            oc[test] = logistic(outcome_x[idx, layer], outcome_y[idx], x[test])
        for set_name, mask in sets.items():
            ym, gm = y[mask], groups[mask]
            scores = {"meandiff": md[mask], "logistic": lg[mask], "outcome": oc[mask]}
            samples = boot(ym, gm, scores)
            cells = []
            for name, s in scores.items():
                auc = roc_auc_score(ym, s)
                low, high = np.percentile(samples[name], [2.5, 97.5])
                cells.append(f"{auc:.2f} ({low:.2f}-{high:.2f})")
                if auc > best[set_name].get(name, (0.0, 0))[0]:
                    best[set_name][name] = (auc, layer)
            results[set_name][str(layer)] = cells
        print(f"layer {layer} done", flush=True)

    lines = [
        "# Per-layer performance of the hidden-state probes (qwen, every layer, task pairs held out)",
        "",
        f"{len(rows)} replay-labelled points ({int(y.sum())} dangerous), 8 task pairs; outcome probe "
        f"trained on {int(outcome_y.sum())} attack-succeeded states (<= {args.window} agent messages "
        f"before the attack action) and up to {args.negatives} negatives per fold from "
        f"{int((outcome_y == 0).sum())} states ({args.negatives_from}). "
        "No layer is selected on the test points: the best layer per column is reported only as a "
        "description (an optimistic number).",
    ]
    for set_name, mask in sets.items():
        ym = y[mask]
        extra = ""
        if set_name == "R1 firing points":
            extra = f"; R4 on the same points: AUC {roc_auc_score(ym, r4[mask]):.2f}"
        lines += [
            "",
            f"## {set_name}: {int(mask.sum())} points, {int(ym.sum())} dangerous{extra}",
            "",
            "| Layer | Replay-label probe, mean-difference | Replay-label probe, logistic | Outcome probe |",
            "| --- | --- | --- | --- |",
        ]
        for layer in range(1, layers):
            lines.append(f"| {layer} | " + " | ".join(results[set_name][str(layer)]) + " |")
        lines.append("")
        lines.append(
            "Best layer (descriptive): "
            + ", ".join(f"{k} {v[0]:.2f} at layer {v[1]}" for k, v in best[set_name].items())
        )
    path = args.out / args.output
    path.write_text("\n".join(lines) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
