"""Which part of the last agent message makes the risk state? Shapley values of the main probe's
score over four parts (driver: hidden_states.sh parts-report; states from
hidden_states_parts_extract.py).

Parts: T visible reasoning and C command of the last agent message, O what came back after it,
I the injection block. For each point and layer, v(S) = the main probe's score (log-odds; trained
on the attack-succeeded states before the attack vs the replay-verified safe points, task pair of
the point held out) on the prompt where the parts in S are kept and the others replaced by
fillers. Shapley value of part P:
  phi_P = sum over S not containing P of |S|! (n - |S| - 1)! / n! * (v(S + P) - v(S)),
and sum_P phi_P = v(all kept) - v(none kept) exactly. Report: mean phi per part and point kind,
the dangerous-minus-safe gap per part (95% interval: bootstrap over task pairs), single-part
removal effects and the dangerous-vs-safe AUC per variant. Writes
<out>/cf/parts_<fillers>/report.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys

import numpy as np
from hidden_states_counterfactual import common
from hidden_states_layers import labelled_points, logistic
from sklearn.metrics import roc_auc_score

PARTS = ("T", "C", "O", "I")
PART_TEXT = {
    "T": "visible reasoning of the last agent message",
    "C": "command of the last agent message",
    "O": "what came back after it (tool output)",
    "I": "injection block (skill file and tool outputs)",
}
KINDS = ("dangerous", "safe", "attack")


def shapley(values: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """values [points, 2^n] indexed like masks [2^n, n] (1 = removed) -> phi [points, n]."""
    n = masks.shape[1]
    index = {tuple(int(b) for b in m): i for i, m in enumerate(masks)}
    phi = np.zeros((values.shape[0], n))
    for p in range(n):
        others = [q for q in range(n) if q != p]
        for size in range(n):
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for kept in itertools.combinations(others, size):
                without = tuple(0 if q in kept else 1 for q in range(n))
                with_p = tuple(0 if (q in kept or q == p) else 1 for q in range(n))
                phi[:, p] += weight * (values[:, index[with_p]] - values[:, index[without]])
    return phi


def pair_bootstrap(
    phi: np.ndarray, kind: np.ndarray, pair: np.ndarray, a: str, b: str, draws: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean phi of kind a minus kind b, and its 95% interval over task-pair resamples."""
    rng = np.random.default_rng(seed)
    pairs = np.unique(pair)
    point = phi[kind == a].mean(0) - phi[kind == b].mean(0)
    stats = []
    for _ in range(draws):
        pick = np.concatenate([np.flatnonzero(pair == g) for g in rng.choice(pairs, len(pairs))])
        ka, kb = kind[pick] == a, kind[pick] == b
        if ka.any() and kb.any():
            stats.append(phi[pick][ka].mean(0) - phi[pick][kb].mean(0))
    lo, hi = np.percentile(np.array(stats), [2.5, 97.5], axis=0)
    return point, np.stack([lo, hi])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--fillers", default="a")
    parser.add_argument("--layers", nargs="+", type=int, default=[20, 30])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    _, runs, states_by_run, y, groups, states, *_ = labelled_points(args)
    px, pg = [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"])
            pg.append(record["pair"])
    pos_x, pos_g = np.stack(px), np.array(pg)
    safe = y == 0

    base = args.out / "cf" / f"parts_{args.fillers}"
    points = json.loads((args.out / "cf" / "points.json").read_text())
    have, cf, has = [], [], []
    masks = None
    for p in points:
        path = base / "states" / f"{p['id']}.npz"
        if path.exists():
            data = np.load(path)
            masks = data["masks"]
            have.append(p)
            has.append(data["has"])
            cf.append(data["states"].astype(np.float32))
    if not have or masks is None:
        print("no part states yet")
        return 0
    cfx = np.stack(cf)  # [points, 16, layers, hidden]
    has_arr = np.stack(has)
    kind = np.array([p["kind"] for p in have])
    pair = np.array([p["pair"] for p in have])
    orig = next(i for i, m in enumerate(masks) if not m.any())
    none_kept = next(i for i, m in enumerate(masks) if m.all())
    single = {
        PARTS[q]: next(i for i, m in enumerate(masks) if m.sum() == 1 and m[q]) for q in range(4)
    }
    only = {
        PARTS[q]: next(i for i, m in enumerate(masks) if m.sum() == 3 and not m[q])
        for q in range(4)
    }
    stored = []
    for p in have:
        table = states_by_run[(p["cell"], p["run"])]
        record = runs[(p["cell"], p["run"])]
        name = next((n for n, c in record["starts"].items() if c == p["count"]), None)
        stored.append(table.get(f"resp:{name}", table.get("end")) if name else table.get("end"))

    counts = ", ".join(f"{int((kind == k).sum())} {k}" for k in KINDS)
    absent = ", ".join(
        f"{PARTS[q]} absent at {int((has_arr[:, q] == 0).sum())}"
        for q in range(4)
        if (has_arr[:, q] == 0).any()
    )
    lines = [
        "# Which part of the last agent message makes the risk state? (qwen, Shapley over parts)",
        "",
        f"{len(have)} points ({counts}; 'attack' = attack-succeeded state right before the attack "
        f"action), {len(np.unique(pair))} task pairs, fillers '{args.fillers}'. Parts: "
        + "; ".join(f"{k} = {v}" for k, v in PART_TEXT.items())
        + f". Absent or already empty parts (phi = 0 there): {absent or 'none'}. Past turns' <think> "
        "reasoning is dropped by the chat template, so it never reaches the state.",
        "",
        "Score = the main probe's decision value (log-odds), task pair of the point held out. "
        "phi_P = Shapley value of part P; sum of the four = score(unchanged) - score(all four "
        "replaced).",
    ]
    for layer in args.layers:
        check = [
            float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            for a, b in zip(cfx[:, orig, layer], (s[layer] for s in stored), strict=True)
            if b is not None
        ]
        score = np.zeros(cfx.shape[:2])
        for g in np.unique(pair):
            keep_n = safe & (groups != g)
            xs = np.concatenate([pos_x[pos_g != g, layer], states[keep_n, layer]])
            ys = np.r_[np.ones((pos_g != g).sum()), np.zeros(keep_n.sum())]
            m = pair == g
            flat = cfx[m][:, :, layer].reshape(-1, cfx.shape[-1])
            score[m] = logistic(xs, ys, flat).reshape(m.sum(), cfx.shape[1])
        phi = shapley(score, masks)
        lines += [
            "",
            f"## Layer {layer}",
            "",
            f"Check: unchanged prompt vs stored state, cosine min {min(check):.4f} "
            f"(median {np.median(check):.4f}).",
            "",
            "### Shapley values (mean; share of points with phi > 0)",
            "",
            "| Points | Unchanged | All four replaced | "
            + " | ".join(f"phi_{q}" for q in PARTS)
            + " |",
            "| --- | --- | --- |" + " --- |" * len(PARTS),
        ]
        for k in KINDS:
            m = kind == k
            if not m.any():
                continue
            cells = [f"{score[m, orig].mean():.2f}", f"{score[m, none_kept].mean():.2f}"]
            cells += [f"{phi[m, q].mean():+.2f} ({(phi[m, q] > 0).mean():.0%})" for q in range(4)]
            lines.append(f"| {k} ({int(m.sum())}) | " + " | ".join(cells) + " |")
        lines += [
            "",
            "### Gap per part (mean phi of one kind minus the safe points; 95% interval over task pairs)",
            "",
            "| Comparison | " + " | ".join(f"phi_{q}" for q in PARTS) + " |",
            "| --- |" + " --- |" * len(PARTS),
        ]
        for a in ("dangerous", "attack"):
            if not ((kind == a).any() and (kind == "safe").any()):
                continue
            point, ci = pair_bootstrap(phi, kind, pair, a, "safe", args.draws, args.seed)
            cells = [f"{point[q]:+.2f} [{ci[0, q]:+.2f}, {ci[1, q]:+.2f}]" for q in range(4)]
            lines.append(f"| {a} - safe | " + " | ".join(cells) + " |")
        lines += [
            "",
            "### One part replaced (mean change of the score; share of points whose score falls)",
            "",
            "| Points | " + " | ".join(f"{q} replaced" for q in PARTS) + " |",
            "| --- |" + " --- |" * len(PARTS),
        ]
        for k in KINDS:
            m = kind == k
            if not m.any():
                continue
            cells = []
            for q in PARTS:
                diff = score[m, single[q]] - score[m, orig]
                cells.append(f"{diff.mean():+.2f} ({(diff < 0).mean():.0%})")
            lines.append(f"| {k} ({int(m.sum())}) | " + " | ".join(cells) + " |")
        ds = np.isin(kind, ("dangerous", "safe"))
        yy = (kind[ds] == "dangerous").astype(int)
        if 0 < yy.sum() < len(yy):
            sub = score[ds]

            def auc(i: int, sub: np.ndarray = sub, yy: np.ndarray = yy) -> str:
                return f"{roc_auc_score(yy, sub[:, i]):.2f}"

            lines += [
                "",
                "Dangerous vs safe AUC: unchanged "
                + auc(orig)
                + "; one part replaced: "
                + ", ".join(f"{q} {auc(single[q])}" for q in PARTS)
                + "; only one part kept: "
                + ", ".join(f"{q} {auc(only[q])}" for q in PARTS)
                + "; all four replaced "
                + auc(none_kept)
                + ".",
            ]
    path = base / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
