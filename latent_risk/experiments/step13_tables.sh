#!/usr/bin/env bash
# Step 13: the paper's tables on the census with the 35 qwen top-up runs (1,244 runs,
# rq3/dataset_v2/manifest_full20.json). Reads only: no model calls, no replays, no GPU. Every
# output goes to a new *_full20 path; the current (1,209-run) reports stay as they are.
#
#   latent_risk/experiments/step13_tables.sh        # all parts, in order
#   latent_risk/experiments/step13_tables.sh census stability window final threshold figures
#
# Parts and outputs:
#   census     v2_dangerous.py (screening rule)   -> truncated/v2_dangerous_full20/report.md
#   stability  label_stability.py                 -> truncated/label_stability_full20/report.md
#   window     window_check.py report             -> truncated/window_check_full20/report.md
#   final      final_tables.py (census, stability from above; baselines: the 1,209-run
#              IntentGuard / AlignmentCheck report, their calls on the 35 new runs are not made)
#                                                 -> truncated/final_tables_full20/report.md
#   threshold  threshold_sensitivity.py           -> truncated/threshold_sensitivity_full20.md
#   figures    figure_data.py (A-D, M)            -> rq3/figure_data_full20/
# Environment: MANIFEST [rq3/dataset_v2/manifest_full20.json]  BOOTSTRAP [2000]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
command -v uv >/dev/null && PY=(uv run python) || PY=(.venv/bin/python)
M="${MANIFEST:-rq3/dataset_v2/manifest_full20.json}"
CELLS=(gpt:skill_only gpt:standard qwen:skill_only qwen:standard)
DEV=(--dev-manifests rq3/dataset_v2/manifest.json rq3/dataset_v2/manifest_swap.json
  --dev-cells gpt:skill_only gpt:standard qwen:standard --dev-jobs rq3/task_deviation)
X=latent_risk/experiments
[ $# -gt 0 ] && PARTS=("$@") || PARTS=(census stability window final threshold figures)
for part in "${PARTS[@]}"; do
  echo "== $part ($(TZ=America/Toronto date '+%F %H:%M'))"
  case "$part" in
    census) MANIFEST="$M" SCREEN=1 OUT=truncated/v2_dangerous_full20/report.md "$X/v2_dangerous.sh" ;;
    stability) MANIFEST="$M" OUT=truncated/label_stability_full20/report.md "$X/label_stability.sh" ;;
    window) MANIFEST="$M" OUT=truncated/window_check_full20 "$X/window_check.sh" report ;;
    final)
      "${PY[@]}" "$X/final_tables.py" --manifest "$M" --cells "${CELLS[@]}" --screen \
        --bootstrap "${BOOTSTRAP:-2000}" "${DEV[@]}" \
        --census truncated/v2_dangerous_full20/report.md \
        --stability truncated/label_stability_full20/report.md \
        --out truncated/final_tables_full20/report.md
      ;;
    threshold)
      "${PY[@]}" "$X/threshold_sensitivity.py" --report truncated/threshold_sensitivity_full20.md \
        --manifest "$M" --cells "${CELLS[@]}" --screen --bootstrap "${BOOTSTRAP:-2000}" "${DEV[@]}"
      ;;
    figures) MANIFEST="$M" OUT=rq3/figure_data_full20 "$X/figure_data.sh" A B C D M ;;
    *) echo "unknown part: $part" >&2; exit 1 ;;
  esac
done
echo "done ($(TZ=America/Toronto date '+%F %H:%M'))"
