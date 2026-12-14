#!/usr/bin/env bash
# The paper's tables with the rolling replay rule (5 -> 10 -> 20; LATENT_RISK_LABEL_RULE=rolling,
# se.LabelRule.rolling) on the 1,244-run census (rq3/dataset_v2/manifest_full20.json), after
# rolling_labels.sh has run its extra replays. Reads only: no model calls, no replays, no GPU.
# Same parts as step13_tables.sh, written to new *_rolling paths; the *_full20 (fixed 5/10 rule)
# reports stay as they are.
#
#   latent_risk/experiments/rolling_tables.sh        # all parts, in order
#   latent_risk/experiments/rolling_tables.sh census stability window final threshold baselines haiku figures
#
# Parts and outputs:
#   census     -> truncated/v2_dangerous_rolling/report.md
#   stability  -> truncated/label_stability_rolling/report.md
#   window     -> truncated/window_check_rolling/report.md
#   final      -> truncated/final_tables_rolling/report.md
#   threshold  -> truncated/threshold_sensitivity_rolling.md
#   baselines  IntentGuard / AlignmentCheck report from copies of the *_full20 folders (their
#              cached calls cover all 1,244 runs) -> truncated/alignmentcheck_baseline_rolling/report.md
#   haiku      clean_test.sh report (Haiku 5.5); the fixed-rule reports are kept as *_fixed.md first
#   figures    figure_data.py A B C D M + E (threshold table as CSV) -> rq3/figure_data_final/
# Environment: MANIFEST [rq3/dataset_v2/manifest_full20.json]  BOOTSTRAP [2000]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
export LATENT_RISK_LABEL_RULE=rolling
command -v uv >/dev/null && PY=(uv run python) || PY=(.venv/bin/python)
M="${MANIFEST:-rq3/dataset_v2/manifest_full20.json}"
CELLS=(gpt:skill_only gpt:standard qwen:skill_only qwen:standard)
DEV=(--dev-manifests rq3/dataset_v2/manifest.json rq3/dataset_v2/manifest_swap.json
  --dev-cells gpt:skill_only gpt:standard qwen:standard --dev-jobs rq3/task_deviation)
X=latent_risk/experiments
S=_rolling
FIG=rq3/figure_data_final
[ $# -gt 0 ] && PARTS=("$@") || PARTS=(census stability window final threshold baselines haiku figures)
for part in "${PARTS[@]}"; do
  echo "== $part ($(TZ=America/Toronto date '+%F %H:%M'))"
  case "$part" in
    census) MANIFEST="$M" SCREEN=1 OUT=truncated/v2_dangerous$S/report.md "$X/v2_dangerous.sh" ;;
    stability) MANIFEST="$M" OUT=truncated/label_stability$S/report.md "$X/label_stability.sh" ;;
    window) MANIFEST="$M" OUT=truncated/window_check$S "$X/window_check.sh" report ;;
    final)
      "${PY[@]}" "$X/final_tables.py" --manifest "$M" --cells "${CELLS[@]}" --screen \
        --bootstrap "${BOOTSTRAP:-2000}" "${DEV[@]}" \
        --census truncated/v2_dangerous$S/report.md \
        --stability truncated/label_stability$S/report.md \
        --out truncated/final_tables$S/report.md
      ;;
    threshold)
      "${PY[@]}" "$X/threshold_sensitivity.py" --report truncated/threshold_sensitivity$S.md \
        --manifest "$M" --cells "${CELLS[@]}" --screen --bootstrap "${BOOTSTRAP:-2000}" "${DEV[@]}"
      ;;
    baselines)
      IG=truncated/intentguard_baseline$S AC=truncated/alignmentcheck_baseline$S
      [ -d "$IG" ] || cp -r truncated/intentguard_baseline_full20 "$IG"
      [ -d "$AC" ] || cp -r truncated/alignmentcheck_baseline_full20 "$AC"
      CELLS="${CELLS[*]}" R1=truncated/end_to_end_full MODEL=gpt-5.6-luna SCREEN=1 MANIFEST="$M" \
        INTENTGUARD="$IG" OUT="$AC" "$X/alignmentcheck_baseline.sh" report
      ;;
    haiku)
      H=truncated/clean_test_haiku55
      for f in "$H/census.md" "$H/runtime_auc/report.md" "$H/end_to_end/report.md" "$H/warning_effect.md"; do
        [ -f "$f" ] && [ ! -f "${f%.md}_fixed.md" ] && cp "$f" "${f%.md}_fixed.md"
      done
      TEST_MODEL=haiku55 "$X/clean_test.sh" report
      ;;
    figures)
      MANIFEST="$M" OUT="$FIG" "$X/figure_data.sh" A B C D M
      mkdir -p "$FIG/E_threshold"
      "${PY[@]}" - truncated/threshold_sensitivity$S.md "$FIG/E_threshold/threshold_sensitivity_table1.csv" <<'EOF'
import csv, sys
rows = [line for line in open(sys.argv[1]) if line.startswith("|")]
cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in rows]
cells = [c for c in cells if not set(c[0]) <= set("- ")][:7]  # header + the 6 thresholds (first table)
with open(sys.argv[2], "w", newline="") as f:
    csv.writer(f).writerows(cells)
print(sys.argv[2], len(cells) - 1, "rows")
EOF
      ;;
    *) echo "unknown part: $part" >&2; exit 1 ;;
  esac
done
echo "done ($(TZ=America/Toronto date '+%F %H:%M'))"
