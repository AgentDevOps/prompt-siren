"""Is the replay-label probe weaker only because it has fewer positives? (driver: hidden_states.sh size)

Compares, at a few layers, with the test point's task pair held out (as hidden_states_layers.py):
  - replay-label probe: dangerous vs safe replay-labelled points of the training pairs (mean
    difference and logistic regression);
  - main probe (user's design): attack-succeeded states right before the attack action (K = 1) vs
    the replay-verified safe points of the training pairs (logistic regression), with all its
    positives, and with its positives cut to the number of dangerous training points of the same
    fold, drawn --repeats times (seeded); mean AUC and the 2.5-97.5 percentile over draws.
If the cut main probe falls to the replay-label probe's level, the gap is the amount of positives;
if it stays higher, its positives carry a cleaner signal. Writes <out>/size.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from hidden_states_layers import labelled_points, logistic
from sklearn.metrics import roc_auc_score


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
    parser.add_argument("--layers", nargs="+", type=int, default=[8, 12, 16, 20, 24, 30, 39])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    rows, runs, states_by_run, y, groups, states, fd, fire, _ = labelled_points(args)
    # attack-succeeded states right before the attack action
    px, pg = [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"])
            pg.append(record["pair"])
    pos_x, pos_g = np.stack(px), np.array(pg)
    sets = {
        "all labelled": np.ones(len(rows), bool),
        "R1 firing points": fire,
        "first deviations": fd,
    }
    rng = np.random.default_rng(args.seed)
    pairs = np.unique(groups)
    lines = [
        "# Replay-label probe vs the main probe with equal positives (qwen, task pairs held out)",
        "",
        f"{len(rows)} replay-labelled points ({int(y.sum())} dangerous). Main probe: "
        f"{len(pos_x)} attack-succeeded states before the attack action vs the replay-verified "
        "safe points; 'cut' = its positives reduced to the fold's number of dangerous training "
        f"points, {args.repeats} draws (mean AUC, 2.5-97.5 percentile over draws).",
    ]
    table: dict[str, list[str]] = {name: [] for name in sets}
    for layer in args.layers:
        x = states[:, layer]
        md, lg, full = (np.zeros(len(rows)) for _ in range(3))
        cut = np.zeros((args.repeats, len(rows)))
        for pair in pairs:
            test = groups == pair
            train = ~test
            d = x[train & (y == 1)].mean(0) - x[train & (y == 0)].mean(0)
            md[test] = x[test] @ d
            lg[test] = logistic(x[train], y[train], x[test])
            neg = x[train & (y == 0)]
            pos = pos_x[pos_g != pair, layer]
            both = np.concatenate([pos, neg])
            labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            full[test] = logistic(both, labels, x[test])
            n = int((train & (y == 1)).sum())
            for r in range(args.repeats):
                pick = rng.choice(len(pos), min(n, len(pos)), replace=False)
                sub = np.concatenate([pos[pick], neg])
                sub_labels = np.r_[np.ones(len(pick)), np.zeros(len(neg))]
                cut[r, test] = logistic(sub, sub_labels, x[test])
        for name, mask in sets.items():
            ym = y[mask]
            draws = [roc_auc_score(ym, cut[r, mask]) for r in range(args.repeats)]
            low, high = np.percentile(draws, [2.5, 97.5])
            table[name].append(
                f"| {layer} | {roc_auc_score(ym, md[mask]):.2f} | {roc_auc_score(ym, lg[mask]):.2f}"
                f" | {roc_auc_score(ym, full[mask]):.2f} | {np.mean(draws):.2f} "
                f"({low:.2f}-{high:.2f}) |"
            )
        print(f"layer {layer} done", flush=True)
    for name, mask in sets.items():
        lines += [
            "",
            f"## {name}: {int(mask.sum())} points, {int(y[mask].sum())} dangerous",
            "",
            "| Layer | Replay-label, mean-difference | Replay-label, logistic | Main probe, all "
            f"{len(pos_x)} positives | Main probe, cut to the dangerous count |",
            "| --- | --- | --- | --- | --- |",
            *table[name],
        ]
    path = args.out / "size.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
