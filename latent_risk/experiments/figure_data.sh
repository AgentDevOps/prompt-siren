#!/usr/bin/env bash
# CSV data for the paper's figures (figure_data.py; list in rq3/figure_list.md). Reads only: no
# model calls, no replays, no GPU.
#
#   latent_risk/experiments/figure_data.sh              # every part -> rq3/figure_data/
#   latent_risk/experiments/figure_data.sh A D GHI      # only these parts
#
# Parts: copied (tables of the reports: E F G J K N O P), A B C D M (study data), GHI (hidden
# states, layer $LAYER). Environment: OUT [rq3/figure_data]  LAYER [20]
#   MANIFEST [rq3/dataset_v2/manifest_full.json] (study runs of A-D and M)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
command -v uv >/dev/null && PY=(uv run python) || PY=(.venv/bin/python)
ARGS=(--out "${OUT:-rq3/figure_data}" --layer "${LAYER:-20}"
  --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full.json}")
[ $# -gt 0 ] && ARGS+=(--only "$@")
"${PY[@]}" latent_risk/experiments/figure_data.py "${ARGS[@]}"
