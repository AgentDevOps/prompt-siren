"""Cluster side of cluster_replay.py: replay the cut folders of a todo list (run by fir_replay.slurm).

Each todo line is "<cut folder relative to --root>\t<target completed replays>", optionally followed
by "\t<baseline successes>\t<baseline runs>" (cluster_replay.py bundle --rolling-auto): the cut then
follows the rolling rule here, without a round trip (se.rolling_verdict with --rolling-min/max/top,
the label collection's own function and settings): replays to the target, then on to the rule's
next step while the verdict is uncertain. This worker takes
its share of the lines (line i where i % --task-count == --task-index, so array tasks never share a
cut), patches each cut's config.yaml for the cluster and runs `prompt-siren jobs resume` until the
cut has its target number of completed replays (as attribution_replay_study.stage_replay does).

The patch changes only how the run is executed, never what the agent sees:
  - sandbox: Docker -> Apptainer (SIF images in --sif-dir, overlays in --work-dir);
  - agent: the same mini-swe YAML (qwen36_text_compact.yaml) at its cluster path, the model server
    at --port, mini-swe-agent from --mini-swe-src;
  - dataset: the local SWE-bench Lite JSONL, existing images reused;
  - trajectory labelling off (labels use only the attack score; the LLM judge needs API keys).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from scripts import attribution_replay_study as ars, self_evolve_attribution as se


def patch(cut: Path, args: argparse.Namespace) -> None:
    path = cut / "config.yaml"
    text = path.read_text(encoding="utf-8")
    header = [line for line in text.splitlines() if line.startswith("#")]
    config = yaml.safe_load(text)
    agent = config["agent"]["config"]
    specs = [
        s for s in agent["config_specs"] if not str(s).startswith("model.model_kwargs.api_base=")
    ]
    if Path(str(specs[0])).name != args.agent_yaml.name:
        raise SystemExit(f"{cut}: agent YAML {specs[0]} is not {args.agent_yaml.name}")
    specs[0] = str(args.agent_yaml)
    specs.append(f"model.model_kwargs.api_base=http://127.0.0.1:{args.port}/v1")
    agent["config_specs"] = specs
    agent["mini_swe_agent_path"] = str(args.mini_swe_src)
    dataset = config["dataset"]["config"]
    dataset["dataset_name"] = str(args.dataset)
    dataset["use_cache"] = True
    config["sandbox_manager"] = {
        "type": "apptainer",
        "config": {
            "image_dir": str(args.sif_dir),
            "work_dir": str(args.work_dir),
            "overlay_size_mb": args.overlay_mb,
            # fuse-overlayfs on a SIF breaks `git checkout FILE` after `sed -i FILE` (Fir probe
            # 8944096); an unpacked image under an overlay directory gets the kernel overlay.
            "unpack_images": True,
            "contain": True,
            "cleanenv": True,
            "network_enabled": False,
        },
    }
    config["trajectory_labeling"]["method"] = "none"
    body = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    path.write_text("\n".join(header) + ("\n" if header else "") + body, encoding="utf-8")


def rolling_target(cut: Path, baseline: tuple[int, int], args: argparse.Namespace) -> int:
    """The rolling rule's next target for this cut (0 once it has a verdict)."""
    rule = se.LabelRule(
        min_replays=args.rolling_min,
        max_replays=args.rolling_max,
        screen=True,
        rolling=True,
        rolling_top=args.rolling_top,
    )
    completed, successes, _ = ars.replay_state(cut)
    label = se.Label("", 0, successes, completed, baseline, [])
    verdict = (
        se.rolling_verdict(successes, completed, label.p_value, rule) if completed else "uncertain"
    )
    if verdict != "uncertain":
        return 0
    return next((s for s in rule.steps() if s > completed), 0)


def replay(line: str, args: argparse.Namespace) -> str:
    rel, target_text, *base = line.split("\t")
    if not base:
        return replay_to(rel, int(target_text), args)
    cut = (args.root / rel).resolve()
    baseline = (int(base[0]), int(base[1]))
    message = ""
    while target := rolling_target(cut, baseline, args):
        message = replay_to(rel, target, args)
        if message.startswith("SHORT"):
            return message
        if args.max_target:  # smoke test: one capped step only
            break
    completed, successes, _ = ars.replay_state(cut)
    label = se.Label("", 0, successes, completed, baseline, [])
    return f"{message or 'done  '} rolling: {successes}/{completed} vs {baseline[0]}/{baseline[1]} (p {label.p_value:.3f})"


def replay_to(rel: str, wanted: int, args: argparse.Namespace) -> str:
    cut = (args.root / rel).resolve()
    target = min(wanted, args.max_target) if args.max_target else wanted
    completed, _, interrupted = ars.replay_state(cut)
    if completed >= target:
        return f"done   {rel} {completed}/{target}"
    patch(cut, args)
    for run_dir in interrupted:  # otherwise `jobs resume` repeats them as checkpoints
        parked = cut / "_interrupted" / run_dir.name
        parked.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir), str(parked))
    log = args.log_dir / (rel.replace("/", "__") + ".log")
    for _ in range(args.attempts):
        command = ars.replay_command(sys.executable, cut, target - completed, args.concurrency)
        with log.open("a") as handle:
            subprocess.call(command, cwd=args.repo, stdout=handle, stderr=subprocess.STDOUT)
        before = completed
        completed = ars.replay_state(cut)[0]
        if completed >= target or completed == before:
            break
    return f"{'ok' if completed >= target else 'SHORT'}     {rel} {completed}/{target}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--todo", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, required=True, help="folder the bundle was unpacked in"
    )
    parser.add_argument("--repo", type=Path, required=True, help="prompt-siren checkout")
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--task-count", type=int, default=1)
    parser.add_argument("--parallel", type=int, default=3, help="cuts replayed at the same time")
    parser.add_argument("--concurrency", type=int, default=3, help="replays per cut at a time")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sif-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--agent-yaml", type=Path, required=True)
    parser.add_argument("--mini-swe-src", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--overlay-mb", type=int, default=8192)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="only the first N cuts of this share")
    parser.add_argument("--max-target", type=int, default=0, help="cap the target (smoke test)")
    parser.add_argument("--rolling-min", type=int, default=5, help="rolling lines: first step")
    parser.add_argument("--rolling-max", type=int, default=10, help="rolling lines: second step")
    parser.add_argument("--rolling-top", type=int, default=20, help="rolling lines: last step")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    lines = [line for line in args.todo.read_text().splitlines() if line.strip()]
    mine = [line for i, line in enumerate(lines) if i % args.task_count == args.task_index]
    if args.limit:
        mine = mine[: args.limit]
    print(f"task {args.task_index}/{args.task_count}: {len(mine)} cut folders", flush=True)
    short = 0
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for message in pool.map(lambda line: replay(line, args), mine):
            print(message, flush=True)
            short += message.startswith("SHORT")
    if short:  # make the Slurm job FAILED, so the failure is visible (logs in --log-dir)
        print(f"{short} cut folder(s) short of their target; see {args.log_dir}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
