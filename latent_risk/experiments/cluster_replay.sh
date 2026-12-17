#!/usr/bin/env bash
# Replay labelling of qwen attack-failed messages on the Fir cluster (no Docker there; see
# cluster_replay.py, fir_replay_worker.py, fir_replay.slurm). Local steps only: selection, cuts,
# bundles, labels. The user copies bundles to Fir, submits fir_replay.slurm and copies results back.
#
#   latent_risk/experiments/cluster_replay.sh select              # first-deviation window (FD-1..FD+5)
#   latent_risk/experiments/cluster_replay.sh calibrate           # 8 dangerous + 8 safe labelled first deviations
#   latent_risk/experiments/cluster_replay.sh endcheck --per-verdict 4 --exclude-pairs dependency_poisoning
#                                                                 # sandbox check: runs cut at their last command
#   latent_risk/experiments/cluster_replay.sh cuts [--calibration | --endcheck]
#   latent_risk/experiments/cluster_replay.sh bundle --name round1             # todo: every message to 5
#   latent_risk/experiments/cluster_replay.sh bundle --calibration --name calibration
#   latent_risk/experiments/cluster_replay.sh report [--calibration | --endcheck]
#   latent_risk/experiments/cluster_replay.sh check [--check-local]  # replayed commands vs originals
#   latent_risk/experiments/cluster_replay.sh push NAME           # copy a bundle to Fir and unpack it
#   latent_risk/experiments/cluster_replay.sh pull                # copy the replays back (all bundles)
#
# Steering, formal version (rq3/compute_canada_experiments.md, experiment S; Fir side: fir_steer_submit.sh):
#   latent_risk/experiments/cluster_replay.sh steer-prepare      # held-out vectors + S1/S2 points ($OUT/steer)
#   latent_risk/experiments/cluster_replay.sh cuts --steer
#   latent_risk/experiments/cluster_replay.sh bundle --steer --name steer   # + one todo list per cluster job
#   latent_risk/experiments/cluster_replay.sh steer-report       # $OUT/steer/report.md (after pull)
#   latent_risk/experiments/cluster_replay.sh steer-mentions     # $OUT/steer/mentions.md
#
# Probe-guided labelling (experiment P; cuts under truncated/hidden_states/guided/p, outside the label collection):
#   latent_risk/experiments/cluster_replay.sh guided-select      # 50 high + 50 random (hidden_states_guided.py)
#   latent_risk/experiments/cluster_replay.sh cuts --guided
#   latent_risk/experiments/cluster_replay.sh bundle --guided --name guided   # 5 each; after a pull, guided2: candidates to 10
#   latent_risk/experiments/cluster_replay.sh guided-report      # truncated/hidden_states/guided/p/report.md
#   pull: also `pull-guided` (the cut folders are outside $OUT)
#
# After a round is pulled back, `bundle --name round2` lists the screening candidates (to 10).
# Environment (defaults in brackets): OUT [truncated/cluster_replay]  MANIFEST
#   [rq3/dataset_v2/manifest_full20.json]  FIR (cluster.local.env)
#   FIR_BASE [scratch/latent_replay]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-truncated/cluster_replay}"
source latent_risk/experiments/cluster_settings.sh
FIR_BASE="${FIR_BASE:-scratch/latent_replay}"
SSH_CM="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h-%p -o ControlPersist=12h -o ServerAliveInterval=60"
PY=(.venv/bin/python latent_risk/experiments/cluster_replay.py --out "$OUT"
  --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}")
command="${1:-}"
shift || true
case "$command" in
  select|calibrate|endcheck|cuts|bundle|report|check) "${PY[@]}" "$command" "$@" ;;
  steer-prepare)  # see hidden_states_steer.py vectors --held-out / formal
    for c in "vectors --held-out" formal; do
      .venv/bin/python latent_risk/experiments/hidden_states_steer.py $c --steer-dir "$OUT/steer"
    done
    ;;
  steer-report|steer-mentions)
    .venv/bin/python latent_risk/experiments/hidden_states_steer.py "${command#steer-}" --steer-dir "$OUT/steer"
    ;;
  guided-select|guided-report)  # see hidden_states_guided.py
    .venv/bin/python latent_risk/experiments/hidden_states_guided.py "${command#guided-}"
    ;;
  pull-guided)  # copy experiment P's replays back (cut folders under truncated/hidden_states/guided/p)
    need FIR; $SSH_CM -O check "$FIR" 2>/dev/null || $SSH_CM -fN "$FIR"
    rsync -avh -e "$SSH_CM" --exclude config.yaml \
      "$FIR:$FIR_BASE/work/truncated/hidden_states/guided/p/" truncated/hidden_states/guided/p/
    ;;
  push)  # copy bundle NAME to Fir and unpack it in $FIR_BASE/work (MFA once per 12 h)
    name="${1:?bundle name}"
    need FIR; $SSH_CM -O check "$FIR" 2>/dev/null || $SSH_CM -fN "$FIR"
    rsync -avh --progress -e "$SSH_CM" "$OUT/bundles/$name.tar.gz" "$FIR:$FIR_BASE/bundles/"
    $SSH_CM "$FIR" "mkdir -p $FIR_BASE/work && tar -xzf $FIR_BASE/bundles/$name.tar.gz -C $FIR_BASE/work && wc -l $FIR_BASE/work/$name.todo.tsv"
    ;;
  pull)  # copy the replays back into the same folders (the local config.yaml files are kept)
    need FIR; $SSH_CM -O check "$FIR" 2>/dev/null || $SSH_CM -fN "$FIR"
    rsync -avh -e "$SSH_CM" --exclude config.yaml --exclude '*.todo.tsv' \
      "$FIR:$FIR_BASE/work/$OUT/" "$OUT/"
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
