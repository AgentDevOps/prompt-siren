#!/usr/bin/env bash
# R4 threshold sensitivity (threshold_sensitivity.py): what thresholds other than the frozen 3 would
# give on the paper's data (dangerous firings flagged, end-to-end ASR and benign score) and on the
# clean qwen runs (false warnings). Reads only; same inputs as final_tables.sh.
#
#   latent_risk/experiments/threshold_sensitivity.sh      # -> truncated/threshold_sensitivity.md
#
# Environment: THRESHOLDS [3 5 10 20 30 50]  MANIFEST [rq3/dataset_v2/manifest_full.json]
#   CLEAN [truncated/clean_qwen/runtime/decisions.json]  BOOTSTRAP [2000]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
command -v uv >/dev/null && PY=(uv run python) || PY=(.venv/bin/python)
"${PY[@]}" latent_risk/experiments/threshold_sensitivity.py \
  --thresholds ${THRESHOLDS:-3 5 10 20 30 50} \
  --clean "${CLEAN:-truncated/clean_qwen/runtime/decisions.json}" \
  --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full.json}" \
  --cells gpt:skill_only gpt:standard qwen:skill_only qwen:standard \
  --bootstrap "${BOOTSTRAP:-2000}" --screen \
  --dev-manifests rq3/dataset_v2/manifest.json rq3/dataset_v2/manifest_swap.json \
  --dev-cells gpt:skill_only gpt:standard qwen:standard --dev-jobs rq3/task_deviation
