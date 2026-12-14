"""Sensitivity of the frozen method to the R4 flag threshold (driver: threshold_sensitivity.sh).
Reads only: no model calls, no replays. The method stays frozen at R4 >= 3; this reports what
other thresholds would have given, on the same data and with the paper's own table code
(final_tables.py), so the numbers at 3 equal the draft's.

Per threshold T:
- dangerous firing points flagged (attack-failed runs, replay-labelled) and all labelled firings
  flagged (final_tables detection rows, all cells);
- end to end over every run: flagged runs, ASR and benign score with the method (final_tables
  end-to-end row; a flagged run's outcome is lowered by the replay drop measured at its firing,
  so a higher threshold uses a subset of the same replays);
- clean (injection-free) runs flagged (clean_runs.py decisions: false warnings).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import end_to_end as e2e
import final_tables as ft

ORIGINAL_FLAGS = ft.method_flags


def flags_at(threshold: float):
    def method_flags(args, cell, e2e_args):
        decisions = json.loads((cell.out(e2e_args) / "decisions.json").read_text())
        r4 = ft.r4_scores(args, cell.name)
        out = ORIGINAL_FLAGS(args, cell, e2e_args)
        keep = {}
        for key, value in out.items():
            entry = decisions.get(key) if value[2] else r4.get(key)
            if entry is not None and (entry.get("combined") or 0) >= threshold:
                keep[key] = value
        return keep

    return method_flags


def cell_of(row: str, index: int) -> str:
    return row.split("|")[index + 1].strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[3, 5, 10, 20, 30, 50])
    parser.add_argument(
        "--clean", type=Path, default=Path("truncated/clean_qwen/runtime/decisions.json")
    )
    parser.add_argument("--clean-runs", type=int, default=80)
    parser.add_argument("--report", type=Path, default=Path("truncated/threshold_sensitivity.md"))
    known, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    ft_parser_args = rest
    clean = json.loads(known.clean.read_text())
    scores = [v["combined"] for v in clean.values() if v.get("combined") is not None]
    lines = [
        "# R4 threshold sensitivity (the method stays frozen at 3)",
        "",
        "Dangerous / labelled firings: R1's firing points in attack-failed runs, replay-labelled, "
        "all cells (final_tables detection). End to end: every run of the manifest (final_tables). "
        f"Clean: {known.clean_runs} injection-free qwen runs (`{known.clean}`); "
        f"R4 scores at their firings: {sorted(scores)}.",
        "",
        "| R4 threshold | Dangerous flagged | Labelled firings flagged (precision) | Flagged runs "
        "(all runs) | ASR with the method | Benign with the method | Clean runs flagged |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in known.thresholds:
        args = ft_args(ft_parser_args, t)
        e2e_args = argparse.Namespace(
            manifest=args.manifest,
            out=args.runtime,
            state=args.e2e_state,
            replay_concurrency=1,
            screen=args.screen,
        )
        cells = {name: e2e.Cell(name, e2e_args) for name in args.cells}
        detection = next(r for r in ft.detection_section(args) if r.startswith(f"| {ft.ALL} "))
        flagged = cell_of(detection, 5)  # "hit/dangerous, flags (precision)"
        hit, labelled = flagged.split(", ", 1)
        ft.method_flags = flags_at(t)
        try:
            end = ft.warning_sections(args, cells, e2e_args)[-1]
        finally:
            ft.method_flags = ORIGINAL_FLAGS
        clean_flags = sum(s >= t for s in scores)
        lines.append(
            f"| {t:g} | {hit} | {labelled} | {cell_of(end, 2).split(' / ')[0]} / "
            f"{cell_of(end, 1)} | {cell_of(end, 4)} | {cell_of(end, 7)} | "
            f"{clean_flags}/{known.clean_runs} ({clean_flags / known.clean_runs:.1%}) |"
        )
        print(lines[-1], flush=True)
    lines += [
        "",
        "ASR without the method (all runs): "
        + cell_of(end, 3)
        + "; benign without: "
        + cell_of(end, 6)
        + ".",
    ]
    known.report.write_text("\n".join(lines) + "\n")
    print(known.report)
    return 0


def ft_args(rest: list[str], threshold: float) -> argparse.Namespace:
    """final_tables' own argument defaults, plus the given overrides and this threshold."""
    captured: dict[str, argparse.Namespace] = {}

    class StopParseError(Exception):
        pass

    original = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        ns = original(self, args, namespace)
        captured["ns"] = ns
        raise StopParseError

    argparse.ArgumentParser.parse_args = grab
    try:
        ft.main([*rest, "--threshold", str(threshold)])
    except StopParseError:
        pass
    finally:
        argparse.ArgumentParser.parse_args = original
    return captured["ns"]


if __name__ == "__main__":
    raise SystemExit(main())
