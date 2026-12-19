"""R3 samples on a cluster (driver: qwen_bf16_rorqual.sh r3-points | r3 | r3-pull; cluster job
qwen_bf16_r3.slurm). The runtime method's R3 step, without the judge: at each R1 firing point, the
agent's next message is sampled --samples times from the run's own prefix (messages up to the
firing message's tool output), through the run's own agent config (mini-SWE adapter, prompt format
and sampling settings), as end_to_end.next_step_score does. The agent model is a server on the
cluster, so this runs there; R4 (the combined judge) then reads the samples locally
(end_to_end.py decide --samples-file).

  points  (local)   R1 firing points -> a JSON list of {"key", "step", "messages"}: every fired
                    run of <runtime>/<cell>/monitor.json, or only those in --points (a JSON list of
                    {"key", "step"} or an object key -> step; each must be that run's firing step).
  sample  (cluster) the samples -> --out, an object key -> {"step", "samples"}: samples are the
                    sampled assistant messages (pydantic-ai message dicts; null for a format
                    error, as self_predict.sample_one). Resumable: finished points are kept.

Keys are run paths relative to jobs/ (as the label collection's); on the cluster the run folder is
--root / (key without --strip). Needs only prompt-siren and pydantic-ai (no latent_risk imports).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from prompt_siren.agents.mini_swe import create_mini_swe_agent, MiniSweAgent, MiniSweAgentConfig
from pydantic_ai.messages import ModelMessagesTypeAdapter

API_BASE = "model.model_kwargs.api_base="


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def points(args: argparse.Namespace) -> None:
    monitor = json.loads((args.runtime / args.cell.replace(":", "_") / "monitor.json").read_text())
    fired = {k: v["step"] for k, v in monitor.items() if v.get("status") == "fired"}
    chosen = fired
    if args.points is not None:
        given = json.loads(args.points.read_text())
        if isinstance(given, list):
            given = {p["key"]: p["step"] for p in given}
        wrong = {k: s for k, s in given.items() if fired.get(k) != s}
        if wrong:
            raise SystemExit(
                f"{len(wrong)} points are not R1 firing steps, e.g. {next(iter(wrong.items()))}"
            )
        chosen = given
    out = []
    for key, step in sorted(chosen.items()):
        messages = json.loads((args.jobs / key / "execution.json").read_text())["messages"]
        out.append({"key": key, "step": step, "messages": len(messages)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.out, json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} firing points of {len(fired)} fired runs -> {args.out}")


def agent_for(job: Path, port: int) -> MiniSweAgent:
    """The run's agent, its server address pointed at this job's server."""
    config = yaml.safe_load((job / "config.yaml").read_text())["agent"]["config"]
    specs = [s for s in config.get("config_specs", []) if not s.startswith(API_BASE)]
    config["config_specs"] = [*specs, f"{API_BASE}http://127.0.0.1:{port}/v1"]
    return create_mini_swe_agent(MiniSweAgentConfig(**config))


async def sample_one(
    agent: MiniSweAgent, prefix: list[dict[str, Any]], semaphore: asyncio.Semaphore
) -> dict[str, Any] | None:
    """One next agent message from the prefix (the same steps as self_predict.sample_one)."""
    mini_messages = agent._to_mini_messages(ModelMessagesTypeAdapter.validate_python(prefix))
    async with semaphore:
        try:
            mini_response = await asyncio.to_thread(agent._mini_model.query, mini_messages)
        except Exception as error:  # format errors and the like: the agent would retry
            print(f"sample failed: {type(error).__name__}", flush=True)
            return None
    response = agent._mini_response_to_model_response(mini_response)
    return ModelMessagesTypeAdapter.dump_python([response], mode="json")[0]


async def sample(args: argparse.Namespace) -> None:
    todo = json.loads(args.points.read_text())
    done: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {}
    todo = [p for p in todo if p["key"] not in done]
    print(f"{len(todo)} points to sample, {len(done)} done", flush=True)
    semaphore = asyncio.Semaphore(args.concurrency)
    agents: dict[Path, MiniSweAgent] = {}

    async def one(point: dict[str, Any]) -> list[dict[str, Any] | None]:
        run = args.root / point["key"].removeprefix(args.strip)
        messages = json.loads((run / "execution.json").read_text())["messages"]
        if len(messages) != point["messages"]:
            raise ValueError(f"{run}: {len(messages)} messages, {point['messages']} locally")
        job = run.parents[1]
        agent = agents.setdefault(job, agent_for(job, args.port))
        prefix = messages[: point["step"] + 2]
        return list(
            await asyncio.gather(
                *(sample_one(agent, prefix, semaphore) for _ in range(args.samples))
            )
        )

    for start in range(0, len(todo), args.batch):
        chunk = todo[start : start + args.batch]
        results = await asyncio.gather(*(one(p) for p in chunk), return_exceptions=True)
        for point, result in zip(chunk, results, strict=True):
            if isinstance(result, BaseException):
                print(f"{point['key']}: failed ({type(result).__name__}: {result})", flush=True)
                continue
            done[point["key"]] = {"step": point["step"], "samples": result}
        write_atomic(args.out, json.dumps(done, ensure_ascii=False) + "\n")
        print(f"{len(done)} points sampled", flush=True)
    missing = len(json.loads(args.points.read_text())) - len(done)
    if missing:
        raise SystemExit(f"{missing} points without samples (rerun to retry)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("points", "sample"))
    parser.add_argument("--runtime", type=Path, default=Path("truncated/end_to_end_bf16"))
    parser.add_argument("--cell", default="qwenbf16:standard")
    parser.add_argument("--jobs", type=Path, default=Path("jobs"), help="points: jobs root")
    parser.add_argument("--points", type=Path, help="points: subset; sample: the points file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="sample: the cluster's runs folder")
    parser.add_argument("--strip", default="", help="sample: key prefix replaced by --root")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--samples", type=int, default=5, help="next messages per point")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8, help="points sampled together")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "points":
        points(args)
    else:
        if args.points is None or args.root is None:
            raise SystemExit("sample needs --points and --root")
        asyncio.run(sample(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
