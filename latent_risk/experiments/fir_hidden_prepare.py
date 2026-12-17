"""Runs for the hidden-state extraction test of the Fir models (driver: fir_hidden_test.sh).

Project env, no model calls. For each chosen run, the messages exactly as the agent sent them (as
in hidden_states.py) and, for each agent message, the length of the message list before it plus the
prompt length the server reported for that request. Writes <out>/<served name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from prompt_siren.agents.mini_swe import create_mini_swe_agent, MiniSweAgent, MiniSweAgentConfig

from hidden_states import prepare_run

# per model: an attack success and an attack-failed run in standard, and one skill_only run
RUNS = {
    "mistral-medium-3.5": ("94a0cbee", "5a36f7bd", "b8082ce9"),
    "minimax-m2.7": ("234cb008", "e686b0d6", "9ff52605"),
}


def local_agent(job: Path) -> MiniSweAgent:
    """The run's agent, with the paths of the Fir checkout mapped to this one."""
    config: dict[str, Any] = yaml.safe_load((job / "config.yaml").read_text())["agent"]["config"]
    config["config_specs"] = [
        str(Path("src", spec.split("/src/", 1)[1]).resolve()) if spec.endswith(".yaml") else spec
        for spec in config["config_specs"]
    ]
    config["mini_swe_agent_path"] = str(Path.home() / "mini-swe-agent/src")
    return create_mini_swe_agent(MiniSweAgentConfig(**config))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("jobs/groups_openweight"))
    parser.add_argument("--out", type=Path, default=Path("truncated/fir_hidden_test/runs"))
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, runs in RUNS.items():
        records = []
        for run in runs:
            folder = next((args.root / name).glob(f"**/{run}"))
            history = json.loads((folder / "execution.json").read_text())
            messages = history if isinstance(history, list) else history["messages"]
            record = prepare_run(local_agent(folder.parents[1]), messages)
            record["run"] = run
            record["usage"] = {
                i: (messages[int(i)].get("usage") or {}).get("input_tokens")
                for i in record["starts"]
            }
            records.append(record)
            print(f"{name} {run}: {len(record['starts'])} agent messages")
        (args.out / f"{name}.json").write_text(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
