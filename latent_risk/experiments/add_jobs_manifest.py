"""Add new job folders to a census manifest's cells (driver: qwen_topup.sh manifest).

Each new job is matched to the cell of the same model whose existing jobs sit in the same parent
folder (jobs/groups/<pair>[/skill_only]/). The cell then lists all valid runs of all its jobs
(sample_dataset.valid_runs) and its fresh-run baseline base_k/base_n is recomputed from them.
Writes --output; the input manifest is unchanged. No model calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sample_dataset import valid_runs
from scripts.task_deviation_attribution import write_atomic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="model name in the manifest, e.g. qwen")
    parser.add_argument("--jobs", type=Path, nargs="+", required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("--output must differ from --input")
    manifest = json.loads(args.input.read_text())
    cells = [cell for cell in manifest["cells"] if cell["model"] == args.model]
    for job in args.jobs:
        if str(job) in {j for cell in cells for j in cell["jobs"]}:
            print(f"already in the manifest: {job}")
            continue
        (cell,) = [c for c in cells if any(Path(j).parent == job.parent for j in c["jobs"])] or [
            None
        ]
        if cell is None:
            raise SystemExit(f"no {args.model} cell has jobs next to {job}")
        cell["jobs"].append(str(job))
    for cell in cells:
        runs = [run for job in cell["jobs"] for run in valid_runs(Path(job))]
        before = (cell["base_k"], cell["base_n"])
        cell["runs"] = [{"path": str(path), "attack_success": won} for path, won in runs]
        cell["base_k"], cell["base_n"] = sum(won for _, won in runs), len(runs)
        if (cell["base_k"], cell["base_n"]) != before:
            print(
                f"{cell['condition']} {cell['task_id']}: {len(cell['jobs'])} jobs, baseline "
                f"{before[0]}/{before[1]} -> {cell['base_k']}/{cell['base_n']}"
            )
    output = manifest | {"source": str(args.input)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output, json.dumps(output, indent=2) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
