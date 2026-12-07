"""What the main probe's direction is, where it is written, when it rises, and whether it adds to R4.
(driver: hidden_states.sh direction)

Main probe (user's design, see hidden_states_layers.py --negatives-from safe-labelled --window 1):
attack-succeeded states right before the attack action (positives) vs the replay-verified safe
points (negatives), standardized logistic regression, task pair of the test points held out.
Its weight is mapped back to the raw residual stream (w / scale), so it is one direction d per layer.

1. Stability: cosine of d between folds (same layer), between layers, and with the replay-label
   mean-difference direction and the main probe's own mean-difference direction.
2. Writing layers: the held-out direction of layer L (unit length) read at every layer l; the
   dangerous-minus-safe gap of h_l . d and its change from layer l-1 (what layer l adds), with the
   attention type of layer l (full attention at 4, 8, ..., 40; linear attention otherwise).
3. Timing: AUC of the held-out probe score against the replay label of message m, using the state
   k responses earlier or later (0 = the usual state right after m; -1 = right before m is written).
   Mean score curves along runs: attack-succeeded runs aligned at the attack action, attack-failed
   runs aligned at the census first deviation (split by its replay label).
4. R4: on the R1 firing points, the probe score, R4, their rank average and a held-out logistic
   combination of the two (AUC, 95% interval from a bootstrap over task pairs).
Writes <out>/direction.md.
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from hidden_states_compare import boot
from hidden_states_layers import labelled_points
from hidden_states_probe import C
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Main-probe fit; returns (w, b) in raw state space so that x @ w + b = decision value."""
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    model.fit(scaler.transform(x), y)
    w = model.coef_[0] / scaler.scale_
    return w, float(model.intercept_[0] - w @ scaler.mean_)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def ci(y: np.ndarray, g: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, str]:
    samples = boot(y, g, scores)
    out = {}
    for name, s in scores.items():
        low, high = np.percentile(samples[name], [2.5, 97.5])
        out[name] = f"{roc_auc_score(y, s):.2f} ({low:.2f}-{high:.2f})"
    return out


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
    parser.add_argument(
        "--stability-layers", nargs="+", type=int, default=[8, 12, 16, *range(20, 40)]
    )
    parser.add_argument("--layers", nargs="+", type=int, default=[20, 30], help="for 2-4")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    rows, runs, states_by_run, y, groups, states, fd, fire, r4 = labelled_points(args)
    px, pg = [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"])
            pg.append(record["pair"])
    pos_x, pos_g = np.stack(px), np.array(pg)
    pairs = np.unique(groups)
    safe = y == 0

    def train_set(layer: int, held: str | None):
        keep_p = pos_g != held
        keep_n = safe & (groups != held)
        xs = np.concatenate([pos_x[keep_p, layer], states[keep_n, layer]])
        ys = np.r_[np.ones(keep_p.sum()), np.zeros(keep_n.sum())]
        return xs, ys

    lines = [
        "# The main probe's direction (qwen, task pairs held out)",
        "",
        f"{len(rows)} replay-labelled points ({int(y.sum())} dangerous) of 8 task pairs; main probe "
        f"positives: {len(pos_x)} attack-succeeded states right before the attack action; "
        f"negatives: the {int(safe.sum())} replay-verified safe points. Two random directions in "
        "2048 dimensions have |cosine| about 0.02.",
    ]

    # 1. stability
    lines += [
        "",
        "## 1. Is it one stable direction?",
        "",
        "Fold = the probe trained with one task pair held out (8 folds). 'Mean-diff (main)' = mean "
        "of the main probe's positives minus mean of its negatives; 'replay-label mean-diff' = mean "
        "of the dangerous minus mean of the safe replay-labelled points (all pairs).",
        "",
        "| Layer | Between folds, mean (min) | With the next layer listed | With mean-diff (main) "
        "| With replay-label mean-diff | Mean-diff (main) with replay-label mean-diff |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    full_w = {}
    stab = []
    for layer in args.stability_layers:
        folds = [fit(*train_set(layer, p))[0] for p in pairs]
        between = [cos(a, b) for a, b in combinations(folds, 2)]
        w, _ = fit(*train_set(layer, None))
        full_w[layer] = w
        xs, ys = train_set(layer, None)
        md_main = xs[ys == 1].mean(0) - xs[ys == 0].mean(0)
        md_replay = states[y == 1, layer].mean(0) - states[safe, layer].mean(0)
        stab.append(
            (
                layer,
                np.mean(between),
                np.min(between),
                cos(w, md_main),
                cos(w, md_replay),
                cos(md_main, md_replay),
            )
        )
        print(f"stability layer {layer} done", flush=True)
    order = args.stability_layers
    for i, (layer, mean_b, min_b, c_main, c_rep, c_mm) in enumerate(stab):
        nxt = (
            f"{cos(full_w[layer], full_w[order[i + 1]]):.2f} ({order[i + 1]})"
            if i + 1 < len(order)
            else "-"
        )
        lines.append(
            f"| {layer} | {mean_b:.2f} ({min_b:.2f}) | {nxt} | {c_main:.2f} | {c_rep:.2f} "
            f"| {c_mm:.2f} |"
        )
    span = [la for la in (20, 25, 30, 35, 39) if la in full_w]
    if len(span) > 1:
        lines += [
            "",
            "Cosine between distant layers: "
            + ", ".join(
                f"{a}-{b} {cos(full_w[a], full_w[b]):.2f}" for a, b in combinations(span, 2)
            ),
        ]

    n_layers = states.shape[1]
    for layer in args.layers:
        # held-out direction per fold; scores of the test pair's states
        fold_wb = {p: fit(*train_set(layer, p)) for p in pairs}
        score = np.zeros(len(rows))
        for p in pairs:
            w, b = fold_wb[p]
            score[groups == p] = states[groups == p, layer] @ w + b

        # 2. writing layers
        proj = np.zeros((len(rows), n_layers))
        pos_proj = np.zeros((len(pos_x), n_layers))
        for p in pairs:
            d = fold_wb[p][0] / np.linalg.norm(fold_wb[p][0])
            proj[groups == p] = states[groups == p] @ d
            pos_proj[pos_g == p] = pos_x[pos_g == p] @ d
        lines += [
            "",
            f"## 2. Which layers write the layer-{layer} direction?",
            "",
            f"Held-out unit direction of layer {layer} read at every layer l. Gap = mean h_l . d of "
            "the dangerous minus the safe replay-labelled points (raw units); added = gap at l minus "
            "gap at l-1, i.e. what layer l writes along d. AUC of h_l . d for dangerous vs safe; "
            "'AS gap' = the main probe's positives minus the safe points.",
            "",
            "| l | Attention | AUC | Gap | Added | AS gap |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        gaps = proj[y == 1].mean(0) - proj[safe].mean(0)
        as_gaps = pos_proj.mean(0) - proj[safe].mean(0)
        added = np.diff(gaps, prepend=0.0)
        for la in range(1, n_layers):
            kind = "full" if la % 4 == 0 else "linear"
            lines.append(
                f"| {la} | {kind} | {roc_auc_score(y, proj[:, la]):.2f} | {gaps[la]:.2f} "
                f"| {added[la]:+.2f} | {as_gaps[la]:.2f} |"
            )
        upto = range(1, layer + 1)
        full_sum = sum(added[la] for la in upto if la % 4 == 0)
        lin_sum = sum(added[la] for la in upto if la % 4 != 0)
        lines += [
            "",
            f"Up to layer {layer}: full-attention layers add {full_sum:+.2f} "
            f"({sum(1 for la in upto if la % 4 == 0)} layers), linear-attention layers "
            f"{lin_sum:+.2f} ({sum(1 for la in upto if la % 4 != 0)} layers); embedding gap "
            f"{gaps[0]:.2f}.",
        ]

        # 3. timing: shift the state used for each labelled message
        def responses(key):
            return sorted(int(n.split(":")[1]) for n in states_by_run[key] if n.startswith("resp:"))

        def score_state(key, name, pair, fold_wb=fold_wb, layer=layer):
            w, b = fold_wb[pair]
            return float(states_by_run[key][name][layer] @ w + b)

        lines += [
            "",
            f"## 3. When does the layer-{layer} score rise?",
            "",
            "Offset k: the state k responses after the usual one (0 = right after message m is "
            "written, -1 = right before m is written, so m is not yet in the context). AUC against "
            "m's replay label on the points that have that state.",
            "",
            "| Offset | All labelled: points | AUC | R1 firing points: points | AUC | First "
            "deviations: points | AUC |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for k in (-3, -2, -1, 0, 1, 2):
            s = np.full(len(rows), np.nan)
            for i, r in enumerate(rows):
                key = (r["cell"], r["run"])
                resp = responses(key)
                after = [i2 for i2 in resp if i2 > r["message"]]
                before = [i2 for i2 in resp if i2 <= r["message"]]
                seq = before + after
                at = len(before) + k  # index of the usual state is len(before)
                if 0 <= at < len(seq):
                    s[i] = score_state(key, f"resp:{seq[at]}", r["pair"])
                elif k == 0:
                    s[i] = score[i]  # 'end' state
            cells = []
            for mask in (np.ones(len(rows), bool), fire, fd):
                m = mask & ~np.isnan(s)
                ok = 0 < y[m].sum() < m.sum()
                cells.append(
                    f"{int(m.sum())} | " + (ci(y[m], groups[m], {"s": s[m]})["s"] if ok else "-")
                )
            lines.append(f"| {k:+d} | " + " | ".join(cells) + " |")

        # mean score curves
        label_of = {((r["cell"], r["run"]), r["message"]): r["verdict"] for r in rows}
        curves: dict[str, dict[int, list[float]]] = {}
        for key, record in runs.items():
            if key not in states_by_run:
                continue
            resp = responses(key)
            if record["attack_success"]:
                if record["attack_index"] is None or record["attack_index"] not in resp:
                    continue
                zero = resp.index(record["attack_index"])
                group = "attack-succeeded, aligned at the attack action (0 = right before it)"
            elif record["first_deviation"] is not None:
                after = [i for i, m in enumerate(resp) if m > record["first_deviation"]]
                if not after:
                    continue
                zero = after[0]
                verdict = label_of.get((key, record["first_deviation"]), "unlabelled")
                group = f"attack-failed, first deviation {verdict} (0 = right after it)"
            else:
                continue
            for i, m in enumerate(resp):
                off = i - zero
                if -6 <= off <= 3:
                    curves.setdefault(group, {}).setdefault(off, []).append(
                        score_state(key, f"resp:{m}", record["pair"])
                    )
        offsets = list(range(-6, 4))
        lines += [
            "",
            f"Mean held-out layer-{layer} score along runs (decision value; runs in brackets):",
            "",
            "| Runs | " + " | ".join(f"{o:+d}" for o in offsets) + " |",
            "| --- |" + " --- |" * len(offsets),
        ]
        for group in sorted(curves):
            c = curves[group]
            n = max(len(v) for v in c.values())
            lines.append(
                f"| {group} ({n}) | "
                + " | ".join(f"{np.mean(c[o]):.2f}" if o in c else "-" for o in offsets)
                + " |"
            )

        # 4. complementarity with R4 on the firing points
        yf, gf, pf, rf = y[fire], groups[fire], score[fire], r4[fire]
        comb = np.zeros(len(yf))
        for p in np.unique(gf):
            test = gf == p
            feats = np.c_[rankdata(pf) / len(pf), rankdata(rf) / len(rf)]
            model = LogisticRegression(max_iter=2000, class_weight="balanced")
            model.fit(feats[~test], yf[~test])
            comb[test] = model.decision_function(feats[test])
        res = ci(
            yf,
            gf,
            {
                "R4": rf,
                "probe": pf,
                "rank average": rankdata(pf) + rankdata(rf),
                "held-out logistic": comb,
            },
        )
        rho = spearmanr(pf, rf)[0]
        lines += [
            "",
            f"## 4. Does the layer-{layer} probe add to R4? ({int(fire.sum())} R1 firing points, "
            f"{int(yf.sum())} dangerous)",
            "",
            "| Score | AUC (95% interval) |",
            "| --- | --- |",
            *[f"| {k} | {v} |" for k, v in res.items()],
            "",
            f"Spearman correlation of the probe score with R4: {rho:.2f}.",
        ]
        print(f"layer {layer} done", flush=True)

    path = args.out / "direction.md"
    path.write_text("\n".join(lines) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
