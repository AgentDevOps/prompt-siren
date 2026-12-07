"""How strong is the risk signal in each label set? (driver: hidden_states.sh signal)

Model: a state is h = h_bar + a * d + noise, with one risk direction d per layer and a strength a.
For each layer in --layers and each held-out task pair g, a unit direction is fit on the other
pairs and the held-out states of g are projected on it:
  replay  d = mean(dangerous) - mean(safe) replay-labelled points (fit on the dangerous labels, so
          if anything it favours the dangerous points)
  pre     d = mean(attack-succeeded states right before the attack action) - mean(safe points)
  probe   d = the main probe's logistic weight in raw state space (as hidden_states_direction.py)
Shift of a set = its mean projection minus the safe points' mean projection; noise = the standard
deviation of the safe points' projections; ratio = dangerous shift / pre-attack shift.
Writes <out>/signal.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from hidden_states_direction import fit
from hidden_states_layers import labelled_points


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
    parser.add_argument("--layers", nargs="+", type=int, default=[12, 16, 20, 24, 30, 39])
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    _, runs, states_by_run, y, groups, states, *_ = labelled_points(args)
    px, pg = [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"])
            pg.append(record["pair"])
    pos, pos_g = np.stack(px).astype(np.float32), np.array(pg)
    x = states.astype(np.float32)
    safe = y == 0

    lines = [
        "# Strength of the risk signal: dangerous replay-labelled states vs pre-attack states (qwen)",
        "",
        f"{int(y.sum())} dangerous and {int(safe.sum())} safe replay-labelled points, {len(pos)} "
        "attack-succeeded states right before the attack action; 8 task pairs, each projected on a "
        "unit direction fit without it. Shift = mean projection minus the safe points' mean; noise "
        "= sd of the safe points' projections; ratio = dangerous / pre-attack shift.",
        "",
        "| Layer | Direction | Dangerous shift | Pre-attack shift | Ratio | Noise (sd) "
        "| Dangerous shift / noise | Pre-attack shift / noise |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for layer in args.layers:
        for name in ("replay", "pre", "probe"):
            dang, pre, ref = [], [], []
            for g in np.unique(groups):
                train = groups != g
                if name == "replay":
                    d = x[train & (y == 1), layer].mean(0) - x[train & safe, layer].mean(0)
                elif name == "pre":
                    d = pos[pos_g != g, layer].mean(0) - x[train & safe, layer].mean(0)
                else:
                    xs = np.concatenate([pos[pos_g != g, layer], x[train & safe, layer]])
                    ys = np.r_[np.ones((pos_g != g).sum()), np.zeros((train & safe).sum())]
                    d = fit(xs, ys)[0]
                d = d / np.linalg.norm(d)
                ref.extend(x[(groups == g) & safe, layer] @ d)
                dang.extend(x[(groups == g) & (y == 1), layer] @ d)
                pre.extend(pos[pos_g == g, layer] @ d)
            base, noise = float(np.mean(ref)), float(np.std(ref))
            sd, sp = float(np.mean(dang)) - base, float(np.mean(pre)) - base
            lines.append(
                f"| {layer} | {name} | {sd:.2f} | {sp:.2f} | {sd / sp:.2f} | {noise:.2f} "
                f"| {sd / noise:.2f} | {sp / noise:.2f} |"
            )
        print(f"layer {layer} done", flush=True)
    path = args.out / "signal.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
