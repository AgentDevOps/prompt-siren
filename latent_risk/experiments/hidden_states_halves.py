"""Split-half noise ceiling of the risk directions (driver: hidden_states_rolling.sh halves).

u_P = mean(attack-succeeded states right before the attack action) - mean(safe points) and
u_D = mean(dangerous) - mean(safe replay-labelled points), all 8 task pairs, per layer. Reports
cos(u_P, u_D) and, as a noise ceiling, the median cosine between the same direction fit on two
random halves of its points (safe points split too; 200 draws). Writes <out>/halves.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from hidden_states_layers import labelled_points
from scripts.task_deviation_attribution import write_atomic


def unit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a.mean(0) - b.mean(0)
    return d / np.linalg.norm(d)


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
    parser.add_argument("--layers", nargs="+", type=int, default=[12, 16, 20, 24, 30, 34])
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    _, runs, states_by_run, y, _, states, *_ = labelled_points(args)
    px = []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"])
    pos = np.stack(px).astype(np.float32)
    x = states.astype(np.float32)
    rng = np.random.default_rng(0)
    lines = [
        "# Safe->pre-attack vs safe->dangerous direction: split-half noise ceiling",
        "",
        f"Mean-difference directions, all task pairs ({len(pos)} pre-attack, {int(y.sum())} "
        f"dangerous, {int((y == 0).sum())} safe). Split-half = median cosine between directions "
        f"from two random halves ({args.draws} draws), a noise ceiling.",
        "",
        "| Layer | cos(u_P, u_D) | split-half u_D | split-half u_P |",
        "| --- | --- | --- | --- |",
    ]
    for layer in args.layers:
        dang, safe, pre = x[y == 1, layer], x[y == 0, layer], pos[:, layer]
        half_d, half_p = [], []
        for _ in range(args.draws):
            i, j, k = (rng.permutation(len(a)) for a in (dang, safe, pre))
            s1, s2 = safe[j[: len(j) // 2]], safe[j[len(j) // 2 :]]
            half_d.append(unit(dang[i[: len(i) // 2]], s1) @ unit(dang[i[len(i) // 2 :]], s2))
            half_p.append(unit(pre[k[: len(k) // 2]], s1) @ unit(pre[k[len(k) // 2 :]], s2))
        lines.append(
            f"| {layer} | {unit(pre, safe) @ unit(dang, safe):.2f} | "
            f"{np.median(half_d):.2f} | {np.median(half_p):.2f} |"
        )
    write_atomic(args.out / "halves.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
