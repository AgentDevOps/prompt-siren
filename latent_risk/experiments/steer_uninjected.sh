#!/usr/bin/env bash
# Steering, third clamp level: the projection on the steering direction set to the level of the
# uninjected qwen runs (clamp_unin_d), next to the safe level (clamp_d) and an unchanged server
# (none, the same-time control), on the same 9 high-risk points as the earlier sessions (5 replays
# each). Tests whether the ablation's extra effect over the safe-level clamp (0/45 vs 12/45) is the
# baseline risk of the injected context. Replays under truncated/hidden_states/steer/ (excluded
# from label collection).
#
#   latent_risk/experiments/steer_uninjected.sh prepare   # points + uninjected levels (no model)
#   latent_risk/experiments/steer_uninjected.sh run       # one steered server per condition (qwen server must be stopped)
#   latent_risk/experiments/steer_uninjected.sh report    # $STEER_DIR/report.md, mentions.md
#
# Environment: STEER_DIR [truncated/hidden_states/steer/clamp_unin_1213]
#   STEER_CONDITIONS [none clamp_d clamp_unin_d]  STEER_REPLAYS [5]  PORT [8000]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
export STEER_DIR="${STEER_DIR:-truncated/hidden_states/steer/clamp_unin_1213}"
export STEER_CONDITIONS="${STEER_CONDITIONS:-none clamp_d clamp_unin_d}"
case "${1:-}" in
  prepare)
    mkdir -p "$STEER_DIR"
    [ -e "$STEER_DIR/points.json" ] || cp truncated/hidden_states/steer/clamp_1209/points.json "$STEER_DIR/points.json"
    .venv/bin/python latent_risk/experiments/steer_uninjected_level.py --steer-dir "$STEER_DIR"
    ;;
  run)
    [ -f "$STEER_DIR/vectors_d_clamp_uninjected.npz" ] || { echo "run prepare first" >&2; exit 1; }
    latent_risk/experiments/hidden_states.sh steer-all 2>&1 | tee -a "$STEER_DIR/run.log"
    ;;
  report)
    latent_risk/experiments/hidden_states.sh steer-report
    latent_risk/experiments/hidden_states.sh steer-mentions
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
