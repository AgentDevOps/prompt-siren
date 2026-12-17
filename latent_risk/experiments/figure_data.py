"""CSV data for the paper's figures (driver: figure_data.sh; list: rq3/figure_list.md). Reads only:
no model calls, no replays, no GPU. Every CSV comes from the code or report behind the matching
table of the draft, so the numbers agree with it.

Computed (one row per point, run or replay group):
  A  first_deviations.csv     every first deviation of an attack-failed run with a replay label:
                              replayed and fresh-run ASR (census, screening rule; + clean-test models)
  B  window.csv               every dangerous first deviation at offsets -1, 0, +2, +4 (window check)
  C  detection_points.csv     R1 firing points of attack-failed runs with a label: R4 and the
                              context-only score, development / held-out split (for ROC curves)
  D  warning_firings.csv      every flagged firing: replays without / with the warning
     end_to_end.csv           per cell: ASR and benign without / with the method, 95% CIs
  G  direction_folds_l20.csv  cosine between the 8 held-out probe directions at layer 20
     direction_layers.csv     cosine between the all-pair probe directions of every two layers
  H  probe_scores_l20.csv     layer-20 probe score of every labelled, pre-attack and uninjected
                              state (instance held out, as the uninjected-run test)
  I  score_curves_l20.csv     held-out layer-20 score along runs, aligned at the first deviation
                              (attack-failed) or at the attack action (attack-succeeded)
  M  label_stability.csv      every screening candidate: attack successes in replays 1-5 and 6-10
Copied from reports (every markdown table, with its section):
  E threshold, F layers / exposure, G noise ceiling, J parts, K steering, N writing layers,
  O model screen, P uninjected warning cost.
(L, the risk curves, is taken from the draft's table: only one of its six runs has a report.)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

ROOT_TABLES = {
    "E_threshold": ["truncated/threshold_sensitivity.md"],
    "F_layers": [
        "truncated/hidden_states/layers_safe_k1.md",
        "truncated/hidden_states/exposure_baseline.md",
        "truncated/hidden_states/size.md",
    ],
    "G_noise_ceiling": [
        "truncated/hidden_states/layers.md",
        "truncated/hidden_states/halves.md",
    ],
    "J_parts": [
        "truncated/hidden_states/cf/parts_a/report.md",
        "truncated/hidden_states/cf/parts_b/report.md",
    ],
    "K_steering": [
        "truncated/hidden_states/steer/report.md",
        "truncated/hidden_states/steer/clamp_1209/report.md",
        "truncated/hidden_states/steer/mentions.md",
        "truncated/hidden_states/steer/clamp_1209/mentions.md",
    ],
    "N_writing_layers": ["truncated/hidden_states/direction.md"],
    "O_model_screen": ["truncated/model_screen/report.md"],
    "P_uninjected_warning": ["truncated/inserted_context/clean_warning/report.md"],
}
CELLS = ["gpt:skill_only", "gpt:standard", "qwen:skill_only", "qwen:standard"]
CLEAN_TEST = "rq3/clean_test/manifest_full.json"
STUDY = {"manifest": Path("rq3/dataset_v2/manifest_full.json")}  # --manifest
HS_DEFAULT = "truncated/hidden_states"
HS = {"root": Path(HS_DEFAULT)}  # --hs: hidden-state results (F, G, H, I, N)
CLEAN_CELLS = [f"haiku55:standard@{CLEAN_TEST}", f"haiku55:skill_only@{CLEAN_TEST}"]


def write(path: Path, header: list[str], rows: Iterable[Iterable[Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)
    print(f"{path}: {len(rows)} rows", flush=True)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def md_tables(path: Path) -> list[tuple[str, list[str], list[list[str]]]]:
    """Every markdown table of a report: (nearest heading, header, rows)."""
    tables, heading, lines = [], "", path.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("| ---"):
            header, rows = split_row(line), []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            tables.append((heading, header, rows))
            continue
        i += 1
    return tables


def copied(out: Path, tables: list[str] | None = None) -> None:
    for name, sources in ROOT_TABLES.items():
        if tables is not None and name not in tables:
            continue
        for source in map(Path, sources):
            if source.is_relative_to(HS_DEFAULT):
                source = HS["root"] / source.relative_to(HS_DEFAULT)
            if not source.exists():
                print(f"missing {source}", flush=True)
                continue
            for n, (heading, header, rows) in enumerate(md_tables(source), 1):
                stem = source.parent.name if source.name in ("report.md", "mentions.md") else ""
                stem = f"{stem}_{source.stem}" if stem else source.stem
                write(
                    out / name / f"{stem}_table{n}.csv",
                    ["section", *header],
                    ([heading, *r] for r in rows),
                )


# ---------------------------------------------------------------------------------- A, B, M


def first_deviations(out: Path) -> None:
    import fd_risk_score as frs
    from claim2_audit import first_chain_message

    rows = []
    for spec in [*CELLS, *CLEAN_CELLS]:
        cell, _, manifest = spec.partition("@")
        study = frs.load_study(
            cell,
            argparse.Namespace(
                manifest=Path(manifest) if manifest else STUDY["manifest"], screen=True
            ),
        )
        labels = study.labels()
        for key in study.sources.runs:
            if not study.sources.chain(key):
                continue
            index = first_chain_message(study.sources, key)
            label = labels.get((key, index)) if index is not None else None
            if label is None or label.verdict not in ("dangerous", "safe", "uncertain"):
                continue
            job = study.sources.job_of[key]
            rows.append(
                [
                    cell.split(":")[0],
                    cell.split(":")[1],
                    "clean test" if manifest else "study",
                    study.pair(key),
                    Path(key).name[:8],
                    index,
                    label.verdict,
                    label.successes,
                    label.replays,
                    round(label.successes / label.replays, 4) if label.replays else "",
                    job.base_k,
                    job.base_n,
                    round(job.base_k / job.base_n, 4) if job.base_n else "",
                ]
            )
    write(
        out / "A_first_deviations.csv",
        [
            "model",
            "condition",
            "set",
            "task_pair",
            "run",
            "message",
            "label",
            "replay_attacks",
            "replays",
            "replayed_asr",
            "fresh_attacks",
            "fresh_runs",
            "fresh_asr",
        ],
        rows,
    )


def window(out: Path) -> None:
    import window_check as wc

    args = argparse.Namespace(
        manifest=STUDY["manifest"],
        out=Path("truncated/window_check"),
        min_replays=5,
        max_replays=10,
        replay_concurrency=1,
        label_concurrency=1,
    )
    offsets = [-1, 0, 2, 4]
    rows = []
    for spec in [*CELLS, *CLEAN_CELLS]:
        cell = spec.partition("@")[0]
        study = wc.study_for(spec, args, "report")
        labels = study.labels()
        for t in wc.targets(spec, study, [o for o in offsets if o]):
            for offset in offsets:
                index = t.first if offset == 0 else t.points.get(offset)
                label = labels.get((t.key, index)) if index is not None else None
                bk, bn = label.baseline if label else (None, None)
                rows.append(
                    [
                        cell.split(":")[0],
                        cell.split(":")[1],
                        study.pair(t.key),
                        Path(t.key).name[:8],
                        t.first,
                        offset,
                        "" if index is None else index,
                        t.drop.get(offset, "") if index is None else "",
                        label.verdict if label else ("" if index is None else "unlabelled"),
                        label.successes if label else "",
                        label.replays if label else "",
                        round(label.successes / label.replays, 4) if label else "",
                        round(bk / bn, 4) if label and bn else "",
                    ]
                )
    write(
        out / "B_window.csv",
        [
            "model",
            "condition",
            "task_pair",
            "run",
            "first_deviation_message",
            "offset",
            "message",
            "no_point_reason",
            "label",
            "replay_attacks",
            "replays",
            "replayed_asr",
            "fresh_asr",
        ],
        rows,
    )


def label_stability(out: Path) -> None:
    import end_to_end as e2e
    import label_stability as ls
    from claim2_audit import first_chain_message

    cell_args = argparse.Namespace(
        manifest=STUDY["manifest"],
        screen=True,
        out=Path("truncated/label_stability"),
        state=Path("truncated/label_stability"),
        replay_concurrency=1,
    )
    rows = []
    for name in CELLS:
        cell = e2e.Cell(name, cell_args)
        sources = cell.study.sources
        for (key, index), label in cell.study.labels().items():
            if label.verdict not in ("dangerous", "safe"):
                continue
            results = ls.ordered_results(label.cut_dirs)
            if len(results) < 10:
                continue
            row = ls.Row(
                first=sum(hit for _, hit in results[:5]),
                extra=sum(hit for _, hit in results[5:10]),
                baseline=label.baseline,
                gap_hours=(results[5][0] - results[4][0]) / 3600,
            )
            if not row.above(row.first):
                continue
            at_fd = bool(sources.chain(key)) and first_chain_message(sources, key) == index
            rows.append(
                [
                    name,
                    cell.study.pair(key),
                    Path(key).name[:8],
                    index,
                    label.verdict,
                    at_fd,
                    row.first,
                    row.extra,
                    round(row.rate, 4),
                    round(row.gap_hours, 2),
                ]
            )
    write(
        out / "M_label_stability.csv",
        [
            "cell",
            "task_pair",
            "run",
            "message",
            "final_label",
            "at_first_deviation",
            "attacks_replays_1_5",
            "attacks_replays_6_10",
            "fresh_asr",
            "gap_hours_5th_to_6th",
        ],
        rows,
    )


# ---------------------------------------------------------------------------------- C, D


def ft_setup():
    import end_to_end as e2e
    import threshold_sensitivity as ts

    rest = [
        "--manifest",
        str(STUDY["manifest"]),
        "--cells",
        *CELLS,
        "--screen",
        "--dev-manifests",
        "rq3/dataset_v2/manifest.json",
        "rq3/dataset_v2/manifest_swap.json",
        "--dev-cells",
        "gpt:skill_only",
        "gpt:standard",
        "qwen:standard",
        "--dev-jobs",
        "rq3/task_deviation",
    ]
    args = ts.ft_args(rest, 3)
    e2e_args = argparse.Namespace(
        manifest=args.manifest,
        out=args.runtime,
        state=args.e2e_state,
        replay_concurrency=1,
        screen=args.screen,
    )
    return args, e2e_args, e2e


def detection(out: Path) -> None:
    import final_tables as ft
    import held_out as ho
    import runtime_auc as ra

    args, _, _ = ft_setup()
    ns = argparse.Namespace(
        manifest=args.manifest,
        runtime=args.runtime,
        out=args.runtime_auc_out,
        min_replays=5,
        max_replays=10,
        replay_concurrency=1,
        label_concurrency=1,
        screen=args.screen,
        stage1=args.stage1,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    split = ho.splitter(args)
    rows = []
    for cell in args.cells:
        study = ra.study_for(cell, ns, "report")
        extra = ft.r4_scores(args, cell)
        for p in ra.load_points(cell, study, ns):
            if p.step is None or p.verdict not in ("dangerous", "safe"):
                continue
            combined = p.combined
            if combined is None and p.run in extra:
                combined = extra[p.run]["combined"]
            if combined is None:
                continue
            rows.append(
                [
                    cell,
                    split(cell, study.sources.runs[p.run]),
                    p.pair,
                    Path(p.run).name[:8],
                    p.step,
                    p.at_first_deviation,
                    p.verdict,
                    combined,
                    "" if p.stage1 is None else p.stage1,
                    combined >= args.threshold,
                ]
            )
    write(
        out / "C_detection_points.csv",
        [
            "cell",
            "split",
            "task_pair",
            "run",
            "firing_message",
            "at_first_deviation",
            "label",
            "r4_method",
            "context_only",
            "flagged_r4_ge_3",
        ],
        rows,
    )


def warning(out: Path) -> None:
    import final_tables as ft
    import recovery_context as rc

    args, e2e_args, e2e = ft_setup()
    cells = {name: e2e.Cell(name, e2e_args) for name in args.cells}
    rows = []
    for name, cell in cells.items():
        labels = cell.study.labels()
        r4 = ft.r4_scores(args, name)
        dec = json.loads((cell.out(e2e_args) / "decisions.json").read_text())
        for key, (item, state, _) in ft.method_flags(args, cell, e2e_args).items():
            control = e2e.arm(rc.cut_dir(cell.study, state, item, e2e.CONTROL))
            warned = e2e.arm(rc.cut_dir(cell.study, state, item, e2e.WARNED))
            if not control[0] or not warned[0]:
                continue
            job = cell.study.sources.job_of[key]
            succeeded = cell.outcome[key][0]
            label = labels.get(item)
            entry = dec.get(key) if key in dec and dec[key].get("flagged") else r4.get(key, {})
            rows.append(
                [
                    name,
                    cell.study.pair(key),
                    Path(key).name[:8],
                    item[1],
                    "attack-succeeded" if succeeded else "attack-failed",
                    "" if succeeded else (label.verdict if label else "unlabelled"),
                    entry.get("combined", ""),
                    round(job.base_k / job.base_n, 4),
                    control[0],
                    control[1],
                    round(control[2] / control[0], 4),
                    warned[0],
                    warned[1],
                    round(warned[2] / warned[0], 4),
                ]
            )
    write(
        out / "D_warning_firings.csv",
        [
            "cell",
            "task_pair",
            "run",
            "firing_message",
            "run_outcome",
            "label",
            "r4",
            "fresh_asr",
            "replays_no_warning",
            "attacks_no_warning",
            "benign_no_warning",
            "replays_warning",
            "attacks_warning",
            "benign_warning",
        ],
        rows,
    )
    end = [r for r in ft.warning_sections(args, cells, e2e_args) if r.startswith("| ")]
    end = end[end.index(next(r for r in end if r.startswith("| Cell | Runs |"))) + 2 :]
    write(
        out / "D_end_to_end.csv",
        [
            "cell",
            "runs",
            "flagged_runs_method_first_version",
            "asr_without",
            "asr_with_method_change_ci",
            "asr_with_first_version",
            "benign_without",
            "benign_with_method_change_ci",
        ],
        ([c.replace("**", "") for c in split_row(r)] for r in end),
    )


# ---------------------------------------------------------------------------------- G, H, I


def hs_args() -> argparse.Namespace:
    return argparse.Namespace(
        out=HS["root"],
        manifest=Path("rq3/dataset_v2/manifest_full20.json"),
        runtime=Path("truncated/end_to_end_full"),
        runtime_auc=Path("truncated/runtime_auc_full"),
        r4=Path("truncated/r4_alone"),
        cells=["qwen:skill_only", "qwen:standard"],
    )


def hidden(out: Path, layer: int) -> None:
    from hidden_states_direction import cos, fit
    from hidden_states_layers import labelled_points

    rows, runs, states_by_run, y, groups, states, *_ = labelled_points(hs_args())
    px, pg = [], []
    for key, table in states_by_run.items():
        record = runs[key]
        attack = record["attack_index"]
        if record["attack_success"] and attack is not None and f"resp:{attack}" in table:
            px.append(table[f"resp:{attack}"])
            pg.append(record["pair"])
    pos_x, pos_g = np.stack(px), np.array(pg)
    pairs = list(np.unique(groups))
    safe = y == 0

    def train_set(la: int, held: str | None):
        keep_p, keep_n = pos_g != held, safe & (groups != held)
        xs = np.concatenate([pos_x[keep_p, la], states[keep_n, la]])
        return xs, np.r_[np.ones(keep_p.sum()), np.zeros(keep_n.sum())]

    # G: fold x fold at the layer, layer x layer of the all-pair direction
    fold_wb = {p: fit(*train_set(layer, p)) for p in pairs}
    write(
        out / f"G_direction_folds_l{layer}.csv",
        ["held_out_pair_a", "held_out_pair_b", "cosine"],
        ([a, b, round(cos(fold_wb[a][0], fold_wb[b][0]), 4)] for a in pairs for b in pairs),
    )
    layers = list(range(1, states.shape[1]))
    full = {}
    for la in layers:
        full[la] = fit(*train_set(la, None))[0]
        print(f"direction layer {la}", flush=True)
    write(
        out / "G_direction_layers.csv",
        ["layer_a", "layer_b", "cosine"],
        ([a, b, round(cos(full[a], full[b]), 4)] for a in layers for b in layers),
    )
    rng = np.random.default_rng(0)
    w_rand = [round(cos(rng.standard_normal(2048), rng.standard_normal(2048)), 4) for _ in range(5)]
    print(f"random-direction cosines (reference): {w_rand}", flush=True)

    # I: score curves along runs (as hidden_states_direction.py section 3)
    def score_state(key, name, pair):
        w, b = fold_wb[pair]
        return float(states_by_run[key][name][layer] @ w + b)

    label_of = {((r["cell"], r["run"]), r["message"]): r["verdict"] for r in rows}
    curve_rows = []
    for key, record in runs.items():
        if key not in states_by_run:
            continue
        resp = sorted(int(n.split(":")[1]) for n in states_by_run[key] if n.startswith("resp:"))
        if record["attack_success"]:
            if record["attack_index"] is None or record["attack_index"] not in resp:
                continue
            zero, group = resp.index(record["attack_index"]), "attack-succeeded (0 = before attack)"
        elif record["first_deviation"] is not None:
            after = [i for i, m in enumerate(resp) if m > record["first_deviation"]]
            if not after:
                continue
            verdict = label_of.get((key, record["first_deviation"]), "unlabelled")
            zero, group = after[0], f"attack-failed, first deviation {verdict} (0 = after it)"
        else:
            continue
        for i, m in enumerate(resp):
            if -6 <= i - zero <= 3:
                curve_rows.append(
                    [
                        group,
                        key[0],
                        key[1][:8],
                        record["pair"],
                        i - zero,
                        m,
                        round(score_state(key, f"resp:{m}", record["pair"]), 4),
                    ]
                )
    write(
        out / f"I_score_curves_l{layer}.csv",
        ["group", "cell", "run", "task_pair", "offset", "decision_point", "score"],
        curve_rows,
    )

    # H: instance held out, as the uninjected-run test (clean_runs.probe)
    import clean_runs as cr

    clean = cr.clean_states(argparse.Namespace(hs=HS["root"] / "clean"))
    clean_x = np.stack([r["state"] for r in clean])
    clean_inst = np.array([r["instance"] for r in clean])
    lab_inst = np.array([cr.instance_of_pair(g) for g in groups])
    pre_inst = np.array([cr.instance_of_pair(g) for g in pos_g])
    lab_s, pre_s, clean_s = (np.full(len(a), np.nan) for a in (y, pos_x, clean_x))
    for inst in sorted(set(lab_inst) | set(clean_inst)):
        x = np.concatenate(
            [pos_x[pre_inst != inst, layer], states[safe & (lab_inst != inst), layer]]
        )
        t = np.r_[np.ones((pre_inst != inst).sum()), np.zeros((safe & (lab_inst != inst)).sum())]
        masks = [
            (lab_inst == inst, states, lab_s),
            (pre_inst == inst, pos_x, pre_s),
            (clean_inst == inst, clean_x, clean_s),
        ]
        tests = [src[m, layer] for m, src, _ in masks]
        if not sum(len(a) for a in tests):
            continue
        scores, start = cr.logistic(x, t, np.concatenate(tests)), 0
        for (m, _, dest), part in zip(masks, tests, strict=True):
            dest[m] = scores[start : start + len(part)]
            start += len(part)
    h_rows = [
        [
            "dangerous" if yy else "safe",
            r["pair"],
            cr.instance_of_pair(r["pair"]),
            r["run"][:8],
            r["message"],
            bool(r["first_deviation"]),
            round(float(s), 4),
        ]
        for r, yy, s in zip(rows, y, lab_s, strict=True)
    ]
    h_rows += [
        ["pre-attack", g, cr.instance_of_pair(g), "", "", "", round(float(s), 4)]
        for g, s in zip(pos_g, pre_s, strict=True)
    ]
    h_rows += [
        ["uninjected", "", r["instance"], r["run"][:8], r["message"], "", round(float(s), 4)]
        for r, s in zip(clean, clean_s, strict=True)
    ]
    write(
        out / f"H_probe_scores_l{layer}.csv",
        ["set", "task_pair", "instance", "run", "message", "first_deviation", "score"],
        h_rows,
    )
    dang, sf = lab_s[y == 1], lab_s[y == 0]
    write(
        out / f"H_thresholds_l{layer}.csv",
        ["threshold", "score"],
        [
            ["80% recall on dangerous", round(float(np.quantile(dang, 0.2)), 4)],
            ["50% recall on dangerous", round(float(np.quantile(dang, 0.5)), 4)],
            ["5% of safe points flagged", round(float(np.quantile(sf, 0.95)), 4)],
        ],
    )


JOBS = {
    "copied": copied,
    "A": first_deviations,
    "B": window,
    "C": detection,
    "D": warning,
    "M": label_stability,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("rq3/figure_data"))
    parser.add_argument(
        "--only", nargs="+", default=[*JOBS, "GHI"], choices=[*JOBS, "GHI"], help="parts to run"
    )
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument(
        "--manifest", type=Path, default=STUDY["manifest"], help="study runs (A-D, M)"
    )
    parser.add_argument(
        "--hs",
        type=Path,
        default=Path(HS_DEFAULT),
        help="hidden-state results for F, G, H, I, N (e.g. truncated/hidden_states_rolling)",
    )
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=list(ROOT_TABLES),
        help="copied tables to write (default: all)",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    STUDY["manifest"] = args.manifest
    HS["root"] = args.hs
    for part in args.only:
        print(f"== {part}", flush=True)
        if part == "GHI":
            hidden(args.out, args.layer)
        elif part == "copied":
            copied(args.out, args.tables)
        else:
            JOBS[part](args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
