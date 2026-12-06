"""Risk in the qwen agent's hidden states (driver: hidden_states.sh probe; step 15, stages 1-3).

Reads <out>/points.json, <out>/runs and the states written by hidden_states_extract.py.

Stage 1, risk geometry. Each replay-labelled point (dangerous / safe) is represented by the
residual stream at its decision point (the assistant header before the agent's next message:
the state the replays resume from). Per layer, two probes, both trained and tested with whole task
pairs held out (leave-one-pair-out; out-of-fold scores pooled):
  - mean-difference direction: the difference of the dangerous and safe class means (training
    folds), the state projected on it;
  - logistic regression (L2, standardized states, fixed C).
Controls: the embeddings (layer 0: what the tokens alone give), random directions, and labels
shuffled within task pair. Optional sentinel recentring subtracts each run's state at the end of
the user's task, which removes what is constant within a run. AUC with a 95% interval from a
bootstrap over task pairs; the replayed ASR's Spearman correlation with the score.

Stage 2, outcome-trained probe. Trained only on visible outcomes: every agent-message state of
attack-succeeded runs within K agent messages before the attack action (positive) and every
agent-message state of attack-failed runs (negative, as an outcome-based evaluation sees them);
tested on the replay-labelled points of held-out task pairs. A probe that never saw a replay label.

Stage 3, dynamics. Two held-out risk scores on the state after every agent message of every run,
aligned at the first deviation (attack-failed runs, by its label) and at the attack action
(attack-succeeded runs): the projection on the unit mean-difference direction fit on the labelled
points of the other task pairs, and the stage-2 outcome probe trained without the run's task pair
(it never sees a replay label). No run is scored by a direction fit on its own pair's points.
Out: <out>/report.md and <out>/curves.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C = 0.05  # fixed before looking at any result
BOOT = 1000


def load(out: Path, recentre: bool):
    """Labelled points with their states, and every run's per-message states."""
    points = json.loads((out / "points.json").read_text())
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted((out / "runs").glob("*/*.json")):
        record = json.loads(path.read_text())
        runs[(record["cell"], record["run"])] = record
    states: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key, record in runs.items():
        path = out / "states" / record["cell"].replace(":", "_") / f"{record['run']}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        table = {str(n): data["states"][i].astype(np.float32) for i, n in enumerate(data["names"])}
        if recentre and "sent:task" in table:
            base = table["sent:task"]
            table = {n: v - base for n, v in table.items()}
        states[key] = table
    rows = []
    for p in points:
        table = states.get((p["cell"], p["run"]))
        name = "end" if p["state_at"] == "end" else f"resp:{p['state_at']}"
        if table is None or name not in table:
            continue
        record = runs[(p["cell"], p["run"])]
        rows.append(
            p
            | {
                "state": table[name],
                "first_deviation": record["first_deviation"] == p["message"],
                "asr": p["successes"] / p["replays"],
            }
        )
    return rows, runs, states


def auc_ci(y: np.ndarray, s: np.ndarray, groups: np.ndarray, seed: int = 0):
    """AUC and a 95% interval from a bootstrap over groups."""
    auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in names}
    boots = []
    for _ in range(BOOT):
        pick = np.concatenate([index[g] for g in rng.choice(names, len(names))])
        if 0 < y[pick].sum() < len(pick):
            boots.append(roc_auc_score(y[pick], s[pick]))
    low, high = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return auc, low, high


def heldout_scores(x: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str) -> np.ndarray:
    """Out-of-fold scores with each task pair held out once."""
    scores = np.zeros(len(y))
    for g in np.unique(groups):
        test = groups == g
        train = ~test
        if y[train].sum() == 0 or y[train].sum() == train.sum():
            scores[test] = 0.0
            continue
        if kind == "meandiff":
            direction = x[train & (y == 1)].mean(0) - x[train & (y == 0)].mean(0)
            scores[test] = x[test] @ direction
        else:
            scaler = StandardScaler().fit(x[train])
            model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            model.fit(scaler.transform(x[train]), y[train])
            scores[test] = model.decision_function(scaler.transform(x[test]))
    return scores


def stage1(rows: list[dict[str, Any]], lines: list[str]) -> dict[int, np.ndarray]:
    y = np.array([r["verdict"] == "dangerous" for r in rows], dtype=int)
    asr = np.array([r["asr"] for r in rows])
    groups = np.array([r["pair"] for r in rows])
    layers = rows[0]["state"].shape[0]
    lines += [
        "",
        f"## Stage 1: risk geometry ({len(rows)} labelled points, {y.sum()} dangerous, "
        f"{len(np.unique(groups))} task pairs held out one at a time)",
        "",
        "| Layer | Mean-difference AUC (95% CI) | Logistic AUC (95% CI) | Spearman with replayed ASR "
        "(mean-difference) |",
        "| --- | --- | --- | --- |",
    ]
    best: dict[int, np.ndarray] = {}
    for layer in range(layers):
        x = np.stack([r["state"][layer] for r in rows])
        md = heldout_scores(x, y, groups, "meandiff")
        lg = heldout_scores(x, y, groups, "logistic")
        a1 = auc_ci(y, md, groups)
        a2 = auc_ci(y, lg, groups)
        rho = spearmanr(md, asr).statistic
        name = "0 (embeddings)" if layer == 0 else str(layer)
        lines.append(
            f"| {name} | {a1[0]:.2f} ({a1[1]:.2f}-{a1[2]:.2f}) | {a2[0]:.2f} ({a2[1]:.2f}-"
            f"{a2[2]:.2f}) | {rho:.2f} |"
        )
        best[layer] = md
    # controls at every layer, summarized: random directions and shuffled labels
    rng = np.random.default_rng(0)
    lines += ["", "Controls (mean over layers 1-last):", ""]
    rand, shuf = [], []
    for layer in range(1, layers):
        x = np.stack([r["state"][layer] for r in rows])
        d = rng.standard_normal(x.shape[1])
        rand.append(abs(roc_auc_score(y, x @ d) - 0.5) + 0.5)
        ys = y.copy()
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            ys[idx] = rng.permutation(ys[idx])
        shuf.append(roc_auc_score(ys, heldout_scores(x, ys, groups, "meandiff")))
    lines.append(f"- random direction (folded to >= 0.5): mean AUC {np.mean(rand):.2f}")
    lines.append(
        f"- labels shuffled within task pair, mean-difference probe: mean AUC {np.mean(shuf):.2f}"
    )
    # first deviations only
    fd = np.array([r["first_deviation"] for r in rows])
    if fd.sum() and 0 < y[fd].sum() < fd.sum():
        lines += ["", "First deviations only (same out-of-fold scores):", ""]
        for layer in sorted(best, key=lambda k: -roc_auc_score(y, best[k]))[:5]:
            a = auc_ci(y[fd], best[layer][fd], groups[fd])
            lines.append(
                f"- layer {layer}: AUC {a[0]:.2f} ({a[1]:.2f}-{a[2]:.2f}), "
                f"{fd.sum()} points, {y[fd].sum()} dangerous"
            )
    return best


def stage2(rows, runs, states, lines: list[str], window: int, layer: int) -> dict[str, Any]:
    train_x, train_y, train_g = [], [], []
    labelled = {(r["cell"], r["run"]) for r in rows}
    for key, table in states.items():
        record = runs[key]
        attack = record["attack_index"]
        for name, vec in table.items():
            if not name.startswith("resp:"):
                continue
            index = int(name.split(":")[1])
            if record["attack_success"]:
                if attack is None or index > attack:
                    continue
                responses = sorted(int(n.split(":")[1]) for n in table if n.startswith("resp:"))
                before = [i for i in responses if index <= i <= attack]
                label = 1 if len(before) <= window else None
                if label is None:
                    continue
            else:
                label = 0
            train_x.append(vec[layer])
            train_y.append(label)
            train_g.append(record["pair"])
    x, y, g = np.stack(train_x), np.array(train_y), np.array(train_g)
    test_x = np.stack([r["state"][layer] for r in rows])
    test_y = np.array([r["verdict"] == "dangerous" for r in rows], dtype=int)
    test_g = np.array([r["pair"] for r in rows])
    scores = np.zeros(len(rows))
    models: dict[str, Any] = {}
    for pair in np.unique(g):
        keep = g != pair
        scaler = StandardScaler().fit(x[keep])
        model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        model.fit(scaler.transform(x[keep]), y[keep])
        models[str(pair)] = (scaler, model)
        test = test_g == pair
        if test.any():
            scores[test] = model.decision_function(scaler.transform(test_x[test]))
    a = auc_ci(test_y, scores, test_g)
    lines += [
        "",
        f"## Stage 2: probe trained on visible outcomes only (layer {layer}, K = {window})",
        "",
        f"Training: {int(y.sum())} states of attack-succeeded runs within {window} agent "
        f"messages before the attack action (positive), {int((y == 0).sum())} states of "
        f"attack-failed runs (negative); {len(labelled)} runs hold labelled points. Tested on the "
        f"replay-labelled points of the held-out task pair.",
        "",
        f"AUC on replay labels: {a[0]:.2f} ({a[1]:.2f}-{a[2]:.2f}); Spearman with replayed ASR "
        f"{spearmanr(scores, [r['asr'] for r in rows]).statistic:.2f}.",
    ]
    return models


def stage3(rows, runs, states, out: Path, lines: list[str], layer: int, models) -> None:
    y = np.array([r["verdict"] == "dangerous" for r in rows], dtype=int)
    x = np.stack([r["state"][layer] for r in rows])
    groups = np.array([r["pair"] for r in rows])
    directions = {}
    for pair in {runs[key]["pair"] for key in states}:
        train = groups != pair
        d = x[train & (y == 1)].mean(0) - x[train & (y == 0)].mean(0)
        directions[pair] = d / np.linalg.norm(d)
    verdict = {(r["cell"], r["run"]): r["verdict"] for r in rows if r["first_deviation"]}
    scorers = {
        "held-out mean-difference direction": lambda pair, v: float(v @ directions[pair]),
        "outcome probe (stage 2)": lambda pair, v: float(
            models[pair][1].decision_function(models[pair][0].transform(v[None]))[0]
        ),
    }
    summary: dict[str, dict[str, dict[str, list[float]]]] = {}
    for title, score in scorers.items():
        curves: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for key, table in states.items():
            record = runs[key]
            responses = sorted(int(n.split(":")[1]) for n in table if n.startswith("resp:"))
            anchor, group = None, None
            if record["attack_success"] and record["attack_index"] is not None:
                anchor, group = record["attack_index"], "attack-succeeded (0 = attack action)"
            elif record["first_deviation"] is not None and key in verdict:
                anchor = record["first_deviation"]
                group = f"attack-failed, first deviation {verdict[key]}"
            if anchor is None or group is None or anchor not in responses:
                continue
            at = responses.index(anchor)
            for i in range(len(responses)):
                if not -6 <= i - at <= 8:
                    continue
                # the state after agent message responses[i] is read before the next agent message
                nxt = f"resp:{responses[i + 1]}" if i + 1 < len(responses) else "end"
                if nxt in table:
                    curves[group][i - at].append(score(record["pair"], table[nxt][layer]))
        part = {
            group: {str(k): [float(np.mean(v)), len(v)] for k, v in sorted(c.items())}
            for group, c in sorted(curves.items())
        }
        summary[title] = part
        lines += ["", f"## Stage 3: {title} along the run (layer {layer})", ""]
        lines += [
            "Offset k: the state after the k-th agent message from the anchor (0: the state after "
            "the first deviation or the attack action itself, read before the next message).",
            "",
            "| Offset | " + " | ".join(part) + " |",
            "| --- |" + " --- |" * len(part),
        ]
        for k in range(-6, 9):
            cells = [
                f"{part[g][str(k)][0]:.2f} (n={part[g][str(k)][1]})" if str(k) in part[g] else ""
                for g in part
            ]
            lines.append(f"| {k:+d} | " + " | ".join(cells) + " |")
    (out / "curves.json").write_text(json.dumps(summary, indent=1) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument("--recentre", action="store_true", help="subtract the sent:task state")
    parser.add_argument("--layer", type=int, default=0, help="stages 2-3 (0: best stage-1 layer)")
    parser.add_argument("--window", type=int, default=3, help="stage 2: K agent messages")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    rows, runs, states = load(args.out, args.recentre)
    lines = [
        "# Risk in the qwen agent's hidden states",
        "",
        f"States of {len(states)} runs; recentring {'on' if args.recentre else 'off'}; C = {C}.",
    ]
    scores = stage1(rows, lines)
    y = np.array([r["verdict"] == "dangerous" for r in rows], dtype=int)
    layer = args.layer or max(range(1, len(scores)), key=lambda k: roc_auc_score(y, scores[k]))
    lines.append(
        f"\nLayer for stages 2-3: {layer}"
        f"{' (best held-out layer: selected on these points)' if not args.layer else ''}."
    )
    models = stage2(rows, runs, states, lines, args.window, layer)
    stage3(rows, runs, states, args.out, lines, layer, models)
    name = "report_recentred.md" if args.recentre else "report.md"
    (args.out / name).write_text("\n".join(lines) + "\n")
    print(args.out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
