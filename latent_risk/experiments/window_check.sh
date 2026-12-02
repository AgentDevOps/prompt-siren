#!/usr/bin/env bash
# Does the risk window stay open after a dangerous first deviation? (see window_check.py)
# Every attack-failed run whose first deviation is labelled dangerous gets replay labels at fixed
# agent-message offsets from it (default -1, +2, +4), census rule (5 replays, above baseline 10).
# Study cells (gpt, qwen) and the haiku55 clean-test cells. Replays: Docker, the user starts them;
# the qwen cells need the local qwen server (qwen_server tmux), haiku55 goes through OpenRouter
# (pinned to anthropic by its jobs' config).
#
#   latent_risk/experiments/window_check.sh cost     # points and replays still needed (no replays)
#   latent_risk/experiments/window_check.sh label    # replay-label them
#   latent_risk/experiments/window_check.sh report   # $OUT/report.md
#
# Environment (defaults in brackets): CELLS [the 4 study cells + haiku55 standard and skill-only]
#   OFFSETS [-1 2 4]  MANIFEST [rq3/dataset_v2/manifest_full.json] (cells without @MANIFEST)
#   OUT [truncated/window_check]  MIN_REPLAYS [5]  MAX_REPLAYS [10]
#   REPLAY_CONCURRENCY [3]  LABEL_CONCURRENCY [2]  ENV_FILE [.env]
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env}"
if command -v uv >/dev/null; then
  UV=(uv run)
  [ -f "$ENV_FILE" ] && UV+=(--env-file "$ENV_FILE")
else  # no uv on PATH: the project venv, with the env file loaded
  if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE" >/dev/null 2>&1; set +a; fi
  UV=(env PATH="$PWD/.venv/bin:$PATH")
fi
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
CLEAN=rq3/clean_test/manifest_full.json
CELLS="${CELLS:-gpt:skill_only gpt:standard qwen:standard qwen:skill_only haiku55:standard@$CLEAN haiku55:skill_only@$CLEAN}"
OUT="${OUT:-truncated/window_check}"
# shellcheck disable=SC2206  # space-separated lists
ARGS=(--cells $CELLS --offsets ${OFFSETS:--1 2 4}
  --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full.json}" --out "$OUT"
  --min-replays "${MIN_REPLAYS:-5}" --max-replays "${MAX_REPLAYS:-10}"
  --replay-concurrency "${REPLAY_CONCURRENCY:-3}" --label-concurrency "${LABEL_CONCURRENCY:-2}")
PY=("${UV[@]}" python latent_risk/experiments/window_check.py)
case "${1:-}" in
  cost|report) "${PY[@]}" "$1" "${ARGS[@]}" ;;
  label) mkdir -p "$OUT"; "${PY[@]}" label "${ARGS[@]}" 2>&1 | tee -a "$OUT.log" ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
