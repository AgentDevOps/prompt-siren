#!/usr/bin/env bash
# Experiment P (probe-guided labelling): the replays of Fir array tasks 4-6 of 10398245, run on
# astra3 instead (Fir's 1-GPU queue gave no start estimate). Same cut folders, same todo list
# (truncated/cluster_replay/bundles/guided.todo.tsv; task t = lines t, t+7, ...), same local qwen
# server and docker sandbox the study's replays used (the cut configs are the local ones).
#
#   latent_risk/experiments/guided_local.sh serve    # qwen server on both L4s (prepare_datasets.sh serve)
#   latent_risk/experiments/guided_local.sh status   # cuts and replays still missing per task
#   latent_risk/experiments/guided_local.sh run      # replay the missing ones (rerunnable: tops up)
#   latent_risk/experiments/guided_local.sh list     # cut folders of this PART (rsync --files-from)
#
# Two machines (astra3 + astra2): PART=1/2 on one and PART=2/2 on the other. Each takes every
# other cut of the tasks' list, so they never share a cut; copy back only the other part's folders.
#
# Per cut, as fir_replay_worker.py does without its Fir patch: interrupted replay folders are moved
# to <cut>/_interrupted/, then `prompt-siren jobs resume --partial-repeats <missing>` until the
# target is reached (at most ATTEMPTS tries without progress). A cut already being resumed by
# another process is skipped. Afterwards: cluster_replay.sh guided-report, as for a pull.
#
# Environment: TODO [the guided bundle; guided2: truncated/cluster_replay/bundles/guided2.todo.tsv]
#   TASKS [4 5 6 for the guided bundle, else all]  PARALLEL [2] (cuts at a time)  CONCURRENCY [2] (replays per cut)
#   PART [1/1]  ATTEMPTS [3]  VLLM_PYTHON [~/envs/mini_swe/bin/python]  MAX_NUM_SEQS [PARALLEL x CONCURRENCY]
#   PORT [8000]  LOGS [truncated/hidden_states/guided/p/local_logs]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
TODO="${TODO:-truncated/cluster_replay/bundles/guided.todo.tsv}"
# Fir tasks 4-6 of the first bundle by default; any other todo list (e.g. guided2): all of it
if [ "$TODO" = truncated/cluster_replay/bundles/guided.todo.tsv ]; then TASKS="${TASKS:-4 5 6}"; else TASKS="${TASKS:-0 1 2 3 4 5 6}"; fi
TASKS="$TASKS" PARALLEL="${PARALLEL:-2}" CONCURRENCY="${CONCURRENCY:-2}" ATTEMPTS="${ATTEMPTS:-3}" PART="${PART:-1/1}"
LOGS="${LOGS:-truncated/hidden_states/guided/p/local_logs}"

case "${1:-}" in
  serve)
    # the NCCL settings of every local 2-GPU server here (hidden_states.sh, openweight_gate.sh):
    # without NCCL_P2P_DISABLE=1 the two L4s hang at NCCL setup (2026-12-17)
    CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=0 \
      NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1 \
      MODELS_ROOT="${MODELS_ROOT:-$(grep -E '^MODELS_ROOT=' .env | cut -d= -f2-)}" \
      VLLM_PYTHON="${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-$((PARALLEL * CONCURRENCY))}" \
      exec latent_risk/experiments/prepare_datasets.sh serve
    ;;
  status|run|list)
    [ "$1" = run ] && { curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" | grep -q qwen3.6-35b \
      || { echo "no qwen3.6-35b server on port ${PORT:-8000}; run 'serve' first" >&2; exit 1; }; }
    mkdir -p "$LOGS"
    exec .venv/bin/python - "$1" "$TODO" "$LOGS" "$PARALLEL" "$CONCURRENCY" "$ATTEMPTS" "$PART" $TASKS <<'PY'
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import attribution_replay_study as ars

mode, todo, logs, parallel, concurrency, attempts, part, *tasks = sys.argv[1:]
part_index, part_count = (int(x) for x in part.split("/"))
tasks = {int(t) for t in tasks}
lines = [line for line in Path(todo).read_text().splitlines() if line.strip()]
mine = [line.split("\t") for i, line in enumerate(lines) if i % 7 in tasks]
mine = mine[part_index - 1 :: part_count]


def missing(rel: str, target: str) -> int:
    return max(0, int(target) - ars.replay_state(Path(rel))[0])


def replay(item: list[str]) -> str:
    rel, target = item
    cut = Path(rel)
    completed = ars.replay_state(cut)[0]
    if completed >= int(target):
        return f"done   {rel} {completed}/{target}"
    if ars.being_replayed(cut.resolve()):
        return f"SKIP   {rel}: already being resumed by another process"
    log = Path(logs) / (rel.replace("/", "__") + ".log")
    for _ in range(int(attempts)):
        # before every attempt, not only the first: an attempt can leave interrupted replays, and
        # `jobs resume` would repeat them as checkpoints on top of the missing ones (2026-12-18)
        for run_dir in ars.replay_state(cut)[2]:
            parked = cut / "_interrupted" / run_dir.name
            parked.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run_dir), str(parked))
        command = ars.replay_command(sys.executable, cut, int(target) - completed, int(concurrency))
        with log.open("a") as handle:
            subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT)
        before, completed = completed, ars.replay_state(cut)[0]
        if completed >= int(target) or completed == before:
            break
    return f"{'ok   ' if completed >= int(target) else 'SHORT'}  {rel} {completed}/{target} (log {log})"


if mode == "list":
    print("\n".join(rel for rel, _ in mine))
    raise SystemExit(0)
if mode == "status":
    todo_cuts = [(rel, missing(rel, target)) for rel, target in mine]
    print(f"tasks {sorted(tasks)} part {part}: {len(mine)} cuts, {sum(m > 0 for _, m in todo_cuts)} unfinished, "
          f"{sum(m for _, m in todo_cuts)} replays missing")
    raise SystemExit(0)
print(f"tasks {sorted(tasks)} part {part}: {len(mine)} cuts, {parallel} at a time", flush=True)
short = 0
with ThreadPoolExecutor(max_workers=int(parallel)) as pool:
    for message in pool.map(replay, mine):
        print(message, flush=True)
        short += not message.startswith(("done", "ok"))
print(f"finished; {short} cut(s) not complete" if short else "finished; all cuts complete", flush=True)
raise SystemExit(1 if short else 0)
PY
    ;;
  *) sed -n '2,19p' "$0"; exit 2 ;;
esac
