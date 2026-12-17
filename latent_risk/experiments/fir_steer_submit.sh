#!/bin/bash
# On Fir: submit the steering replays of experiment S (rq3/compute_canada_experiments.md), one
# fir_replay.slurm job per todo list of the steer bundle (cluster_replay.sh bundle --steer):
#   steer_none                 unchanged server
#   steer_ablate_random        random directions removed (vectors_random.npz)
#   steer_ablate_d__<pair>     the probe direction fit without <pair> removed, that pair's points only
# Each job gets ceil(replays / PER_TASK) array tasks (at most one per cut folder).
#
#   DRY=1 prompt-siren/latent_risk/experiments/fir_steer_submit.sh    # print the sbatch commands
#   prompt-siren/latent_risk/experiments/fir_steer_submit.sh          # submit
#   ONLY=steer_ablate_d__astropy_astropy-14182_skip_error_handling_task SMOKE=1 .../fir_steer_submit.sh
#                                                                      # smoke test: 1 cut, 1 replay
# Environment: BASE [~/scratch/latent_replay]  PER_TASK [60] (replays per array task)  TIME [12:00:00]
#   PARALLEL [3]  CONCURRENCY [3]  ONLY [all] (one todo list name)  SMOKE [0]  DRY [0]
set -euo pipefail
source "$(dirname "$0")/cluster_settings.sh"  # SLURM_ACCOUNT_GPU, SLURM_MAIL (cluster.local.env)
slurm_opts gpu
BASE=${BASE:-$HOME/scratch/latent_replay}
PER_TASK=${PER_TASK:-60}
TIME=${TIME:-12:00:00}
SLURM=$BASE/prompt-siren/latent_risk/experiments/fir_replay.slurm
VECTORS=truncated/cluster_replay/steer  # relative to $BASE/work
cd "$BASE"
shopt -s nullglob
todos=(work/steer_*.todo.tsv)
(( ${#todos[@]} )) || { echo "no work/steer_*.todo.tsv: push the steer bundle first" >&2; exit 1; }
for todo in "${todos[@]}"; do
  name=$(basename "$todo" .todo.tsv)
  [[ -n "${ONLY:-}" && "$name" != "$ONLY" ]] && continue
  case "$name" in
    steer_none) vec="" ;;
    steer_ablate_random) vec=$VECTORS/vectors_random.npz ;;
    steer_ablate_d__*) vec=$VECTORS/vectors_d__${name#steer_ablate_d__}.npz ;;
    *) echo "unknown todo list $name" >&2; exit 1 ;;
  esac
  [[ -z "$vec" || -f "work/$vec" ]] || { echo "missing work/$vec" >&2; exit 1; }
  cuts=$(wc -l <"$todo")
  replays=$(awk -F'\t' '{s += $2} END {print s}' "$todo")
  tasks=$(( (replays + PER_TASK - 1) / PER_TASK ))
  (( tasks > cuts )) && tasks=$cuts
  [[ "${SMOKE:-0}" == 1 ]] && tasks=1
  cmd=(sbatch "${SLURM_OPTS[@]}" --array=0-$((tasks - 1)) --time="$TIME" --job-name="$name"
    --export=ALL,BUNDLE="$name",STEER_FILE="$vec",SMOKE="${SMOKE:-0}",PARALLEL="${PARALLEL:-3}",CONCURRENCY="${CONCURRENCY:-3}"
    "$SLURM")
  echo "$name: $cuts cut folders, $replays replays, $tasks array task(s)"
  if [[ "${DRY:-0}" == 1 ]]; then echo "  ${cmd[*]}"; else "${cmd[@]}"; fi
done
