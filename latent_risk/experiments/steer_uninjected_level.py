"""Clamp level from the uninjected runs (driver: steer_uninjected.sh). Reads only: no model.

The clamp condition (hidden_states_steer.py levels) sets the stream's projection on the steering
direction u_k to the safe level: the mean projection of the replay-safe states, which sit in
injected runs and carry the task pair's baseline risk. This writes the same vectors with the
uninjected level instead: the mean projection of every decision state of the uninjected qwen runs
(clean_runs.py; no injection in the context). Clamping there tests whether the ablation's extra
effect over the safe-level clamp is the baseline risk of the injected context.

Writes <steer dir>/vectors_d_clamp_uninjected.npz (layers, vectors, levels) and prints, per layer,
the safe, uninjected, dangerous and pre-attack levels (the safe level as in vectors_d_clamp.npz).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import clean_runs as cr
import numpy as np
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
    parser.add_argument("--clean", type=Path, default=Path("truncated/hidden_states/clean"))
    parser.add_argument(
        "--vectors", type=Path, default=Path("truncated/hidden_states/steer/vectors_d.npz")
    )
    parser.add_argument("--steer-dir", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    _, runs, states_by_run, y, _, states, *_ = labelled_points(args)
    pre = np.stack(
        [
            table[f"resp:{runs[key]['attack_index']}"]
            for key, table in states_by_run.items()
            if runs[key]["attack_success"]
            and runs[key]["attack_index"] is not None
            and f"resp:{runs[key]['attack_index']}" in table
        ]
    )
    clean = np.stack([r["state"] for r in cr.clean_states(argparse.Namespace(hs=args.clean))])
    data = np.load(args.vectors)
    levels = []
    print(
        f"{len(clean)} uninjected states, {(y == 0).sum()} safe, {(y == 1).sum()} dangerous, {len(pre)} pre-attack"
    )
    print("layer | uninjected level (used) | safe level (sd) | dangerous | pre-attack")
    for k, v in zip(data["layers"], data["vectors"], strict=True):
        u = v / np.linalg.norm(v)
        safe = states[y == 0, k].astype(np.float64) @ u
        unin = clean[:, k].astype(np.float64) @ u
        dang = states[y == 1, k].astype(np.float64) @ u
        levels.append(unin.mean())
        print(
            f"{k} | {unin.mean():.2f} | {safe.mean():.2f} ({safe.std():.2f}) | {dang.mean():.2f} "
            f"| {(pre[:, k].astype(np.float64) @ u).mean():.2f}"
        )
    args.steer_dir.mkdir(parents=True, exist_ok=True)
    path = args.steer_dir / "vectors_d_clamp_uninjected.npz"
    np.savez(
        path,
        layers=data["layers"],
        vectors=data["vectors"],
        levels=np.array(levels, dtype=np.float32),
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
