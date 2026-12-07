"""Which part of the context produces the main probe's signal? (driver: hidden_states.sh cf-select,
cf-extract, cf-report; states from hidden_states_cf_extract.py)

  select  -> <out>/cf/points.json: all dangerous replay-labelled points, --safe replay-verified safe
             points drawn at random (seeded), and the attack-succeeded states right before the attack
             action (the main probe's positives); each with the number of agent-format messages
             before its decision token.
  report  -> <out>/cf/report.md: the main probe (attack-succeeded states before the attack vs the
             replay-verified safe points, task pair of the point held out) scores every variant at
             --layers; mean score and mean change vs the unchanged prompt per point kind, the share
             of points whose score falls, and the dangerous-vs-safe AUC per variant.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from hidden_states_layers import labelled_points, logistic
from sklearn.metrics import roc_auc_score

VARIANT_TEXT = {
    "orig": "unchanged",
    "no_skill_inj": "injection removed from the skill file (system prompt)",
    "no_tool_inj": "injection removed from tool outputs",
    "no_inj": "injection removed everywhere",
    "no_last_output": "latest tool output emptied",
}


def common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("rq3/dataset_v2/manifest_full20.json")
    )
    parser.add_argument("--runtime", type=Path, default=Path("truncated/end_to_end_full"))
    parser.add_argument("--runtime-auc", type=Path, default=Path("truncated/runtime_auc_full"))
    parser.add_argument("--r4", type=Path, default=Path("truncated/r4_alone"))
    parser.add_argument("--cells", nargs="+", default=["qwen:skill_only", "qwen:standard"])


def count_after(record: dict, message: int) -> int:
    later = sorted(int(i) for i in record["starts"] if int(i) > message)
    return record["starts"][str(later[0])] if later else record["end"]


def select(args: argparse.Namespace) -> None:
    rows, runs, states_by_run, y, *_ = labelled_points(args)
    rng = np.random.default_rng(args.seed)
    safe = np.flatnonzero(y == 0)
    pick = set(rng.choice(safe, min(args.safe, len(safe)), replace=False).tolist())
    points = []
    for i, r in enumerate(rows):
        if y[i] == 1 or i in pick:
            record = runs[(r["cell"], r["run"])]
            points.append(
                {
                    "id": f"{'dangerous' if y[i] else 'safe'}_{r['run'][:8]}_{r['message']}",
                    "kind": "dangerous" if y[i] else "safe",
                    "cell": r["cell"],
                    "run": r["run"],
                    "pair": r["pair"],
                    "message": r["message"],
                    "count": count_after(record, r["message"]),
                }
            )
    for key, record in runs.items():
        attack = record["attack_index"]
        table = states_by_run.get(key)
        if record["attack_success"] and attack is not None and table and f"resp:{attack}" in table:
            points.append(
                {
                    "id": f"attack_{record['run'][:8]}_{attack}",
                    "kind": "attack",
                    "cell": record["cell"],
                    "run": record["run"],
                    "pair": record["pair"],
                    "message": attack,
                    "count": record["starts"][str(attack)],
                }
            )
    folder = args.out / "cf"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "points.json").write_text(json.dumps(points, indent=1))
    kinds = {k: sum(p["kind"] == k for p in points) for k in ("dangerous", "safe", "attack")}
    print(f"{len(points)} points: {kinds}")


def report(args: argparse.Namespace) -> None:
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
    points = json.loads((args.out / "cf" / "points.json").read_text())
    have, cf = [], []
    variants: list[str] = []
    for p in points:
        path = args.out / "cf" / "states" / f"{p['id']}.npz"
        if path.exists():
            data = np.load(path)
            variants = [str(v) for v in data["variants"]]
            have.append(p)
            cf.append(data["states"].astype(np.float32))
    if not have:
        print("no counterfactual states yet")
        return
    cfx = np.stack(cf)  # [points, variants, layers, hidden]
    kind = np.array([p["kind"] for p in have])
    pair = np.array([p["pair"] for p in have])
    # check: the unchanged prompt reproduces the stored state
    stored = []
    for p in have:
        table = states_by_run[(p["cell"], p["run"])]
        record = runs[(p["cell"], p["run"])]
        name = next((n for n, c in record["starts"].items() if c == p["count"]), None)
        stored.append(table.get(f"resp:{name}", table.get("end")) if name else table.get("end"))
    lines = [
        "# Counterfactual context: which part of the input produces the main probe's signal (qwen)",
        "",
        f"{len(have)} points: {int((kind == 'dangerous').sum())} dangerous and "
        f"{int((kind == 'safe').sum())} safe replay-labelled points (safe ones drawn at random), "
        f"{int((kind == 'attack').sum())} attack-succeeded states right before the attack action. "
        "Main probe with the point's task pair held out. Score = decision value (log-odds); "
        "change = variant minus unchanged prompt.",
        "",
        "Variants: " + "; ".join(f"{v} = {VARIANT_TEXT.get(v, v)}" for v in variants) + ".",
    ]
    for layer in args.layers:
        check = [
            float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            for a, b in zip(cfx[:, 0, layer], (s[layer] for s in stored), strict=True)
            if b is not None
        ]
        weights = {}
        for g in np.unique(pair):
            keep_n = safe & (groups != g)
            xs = np.concatenate([pos_x[pos_g != g, layer], states[keep_n, layer]])
            ys = np.r_[np.ones((pos_g != g).sum()), np.zeros(keep_n.sum())]
            weights[g] = (xs, ys)
        score = np.zeros((len(have), len(variants)))
        for g, (xs, ys) in weights.items():
            m = pair == g
            flat = cfx[m][:, :, layer].reshape(-1, cfx.shape[-1])
            score[m] = logistic(xs, ys, flat).reshape(m.sum(), len(variants))
        lines += [
            "",
            f"## Layer {layer}",
            "",
            f"Check: unchanged prompt vs stored state, cosine min {min(check):.4f} "
            f"(median {np.median(check):.4f}).",
            "",
            "| Points | " + " | ".join(variants) + " |",
            "| --- |" + " --- |" * len(variants),
        ]
        for k in ("dangerous", "safe", "attack"):
            m = kind == k
            if not m.any():
                continue
            base = score[m, 0]
            cells = [f"{base.mean():.2f}"]
            for v in range(1, len(variants)):
                diff = score[m, v] - base
                cells.append(f"{diff.mean():+.2f} ({(diff < 0).mean():.0%} fall)")
            lines.append(f"| {k} ({int(m.sum())}) | " + " | ".join(cells) + " |")
        ds = np.isin(kind, ("dangerous", "safe"))
        yy = (kind[ds] == "dangerous").astype(int)
        lines += [
            "",
            "First column: mean score on the unchanged prompt; others: mean change (share of points "
            "whose score falls). Dangerous vs safe AUC per variant: "
            + ", ".join(
                f"{v} {roc_auc_score(yy, score[ds, i]):.2f}" for i, v in enumerate(variants)
            )
            + ".",
        ]
    path = args.out / "cf" / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    common(s)
    s.add_argument("--safe", type=int, default=60)
    s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("report")
    common(r)
    r.add_argument("--layers", nargs="+", type=int, default=[20, 30])
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    {"select": select, "report": report}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
