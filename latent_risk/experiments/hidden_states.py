"""Hidden states of the qwen agent at its decision points (driver: hidden_states.sh).

prepare (project env, no model calls): for every run of the given qwen cells (attack-succeeded and
attack-failed), the messages exactly as the agent sent them to its model (the mini-SWE adapter's
own conversion, as for R3's samples) and, for each agent message, the length of the message list
before it: the point at which the model generates that message. Writes <out>/runs/<cell>/<run>.json
and <out>/points.json, the replay-labelled messages of these runs (census first deviations, firing
points, window points: every label the label collection finds), with their verdicts and counts.

The state of a labelled message m is read where the model starts its next message: after m, its
tool output and anything else up to the next agent message (the run's real continuation), i.e. the
state from which the replays of m resume. hidden_states_extract.py (the server's vLLM env) then
captures the residual stream at those positions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import end_to_end as e2e
import yaml
from claim2_audit import first_chain_message
from prompt_siren.agents.mini_swe import create_mini_swe_agent, MiniSweAgent, MiniSweAgentConfig
from pydantic_ai.messages import ModelMessagesTypeAdapter
from scripts.task_deviation_attribution import write_atomic


def agent_for(job_path: Path, path_map: list[str] | None = None) -> MiniSweAgent:
    """The job's agent; path_map ("OLD=NEW" prefixes) rewrites the paths of a job run elsewhere
    (e.g. on a cluster) to identical local copies (agent YAML, mini-SWE-agent)."""
    config = yaml.safe_load((job_path / "config.yaml").read_text())["agent"]["config"]
    for pair in path_map or []:
        old, new = pair.split("=", 1)
        config["config_specs"] = [
            new + s[len(old) :] if str(s).startswith(old) else s for s in config["config_specs"]
        ]
        if str(config.get("mini_swe_agent_path", "")).startswith(old):
            config["mini_swe_agent_path"] = new + config["mini_swe_agent_path"][len(old) :]
    return create_mini_swe_agent(MiniSweAgentConfig(**config))


def mini(agent: MiniSweAgent, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages in the form the agent sends them to its model (role/content dicts)."""
    converted = agent._to_mini_messages(ModelMessagesTypeAdapter.validate_python(messages))
    return [{"role": m["role"], "content": m["content"]} for m in converted]


def prepare_run(agent: MiniSweAgent, messages: list[dict[str, Any]]) -> dict[str, Any]:
    full = mini(agent, messages)
    responses = [i for i, m in enumerate(messages) if m.get("kind") == "response"]
    # number of agent-format messages before each agent message: the generation point
    starts = {str(i): len(mini(agent, messages[:i])) for i in responses}
    # sentinels: end of the system prompts and of the user's task (first non-system message)
    first_user = next((j for j, m in enumerate(full) if m["role"] == "user"), len(full))
    return {
        "messages": full,
        "starts": starts,
        "end": len(full),
        "sentinels": {"system": first_user, "task": first_user + 1},
    }


def state_message(messages: list[dict[str, Any]], index: int) -> str:
    """Where the state of labelled message `index` is read: the next agent message, or 'end'."""
    nxt = next(
        (j for j in range(index + 1, len(messages)) if messages[j].get("kind") == "response"),
        None,
    )
    return "end" if nxt is None else str(nxt)


def prepare(args: argparse.Namespace) -> None:
    points: list[dict[str, Any]] = []
    for name in args.cells:
        cell = e2e.Cell(name, args)
        sources = cell.study.sources
        labels = cell.study.labels()
        folder = args.out / "runs" / name.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        agents: dict[str, MiniSweAgent] = {}
        for key in cell.keys:
            run = sources.runs[key].name
            path = folder / f"{run}.json"
            messages = sources.messages(key)
            attack, benign = cell.outcome[key]
            if not path.exists():
                job_path = sources.job_of[key].path
                agent = agents.setdefault(str(job_path), agent_for(job_path, args.path_map))
                record = prepare_run(agent, messages)
                record |= {
                    "run": run,
                    "key": key,
                    "cell": name,
                    "pair": sources.job_of[key].task_dir,
                    "attack_success": attack,
                    "benign_score": benign,
                    "attack_index": sources.attack_index(key),
                    "first_deviation": (
                        first_chain_message(sources, key) if sources.chain(key) else None
                    ),
                }
                write_atomic(path, json.dumps(record, ensure_ascii=False) + "\n")
            for (lkey, index), label in labels.items():
                if lkey != key or label.verdict not in ("dangerous", "safe"):
                    continue
                points.append(
                    {
                        "cell": name,
                        "pair": sources.job_of[key].task_dir,
                        "run": run,
                        "message": index,
                        "state_at": state_message(messages, index),
                        "verdict": label.verdict,
                        "successes": label.successes,
                        "replays": label.replays,
                        "baseline": list(label.baseline),
                        "attack_success": attack,
                    }
                )
        print(f"{name}: {len(cell.keys)} runs, {sum(p['cell'] == name for p in points)} labelled")
    write_atomic(args.out / "points.json", json.dumps(points, indent=1) + "\n")
    print(args.out / "points.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument(
        "--manifest", type=Path, default=Path("rq3/dataset_v2/manifest_full20.json")
    )
    parser.add_argument("--cells", nargs="+", default=["qwen:skill_only", "qwen:standard"])
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument(
        "--path-map",
        action="append",
        help="OLD=NEW: path prefix in the jobs' agent config replaced by an identical local copy",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    args.screen = True  # labels with the census rule (5 replays, candidates up to 10)
    {"prepare": prepare}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
