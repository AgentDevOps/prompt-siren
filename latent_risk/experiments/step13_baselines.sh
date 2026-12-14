#!/usr/bin/env bash
# Step 13: the context-only baselines (IntentGuard Plan Gate, AlignmentCheck) on the census with
# the 35 qwen top-up runs (rq3/dataset_v2/manifest_full20.json). The 1,209-run folders are copied
# to *_full20 first, so only the new runs are gated (cached per message) and the old reports stay.
#
#   latent_risk/experiments/step13_baselines.sh check     # old manifest on the copies (-> check_full.md): must equal the draft
#   latent_risk/experiments/step13_baselines.sh monitor   # LLM calls on the new runs (both monitors)
#   latent_risk/experiments/step13_baselines.sh report    # truncated/alignmentcheck_baseline_full20/report.md
#
# Environment: MODEL [gpt-5.6-luna]  CONCURRENCY [8]  ENV_FILE [.env]
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
IG=truncated/intentguard_baseline_full20
AC=truncated/alignmentcheck_baseline_full20
for pair in "truncated/intentguard_baseline_full $IG" "truncated/alignmentcheck_baseline_full $AC"; do
  read -r src dst <<<"$pair"
  [ -d "$dst" ] || { cp -r "$src" "$dst"; echo "copied $src -> $dst"; }
done
CELLS="gpt:skill_only gpt:standard qwen:skill_only qwen:standard"
COMMON=(CELLS="$CELLS" R1=truncated/end_to_end_full MODEL="${MODEL:-gpt-5.6-luna}"
  CONCURRENCY="${CONCURRENCY:-8}" SCREEN=1)
case "${1:-}" in
  check)
    env "${COMMON[@]}" MANIFEST=rq3/dataset_v2/manifest_full.json INTENTGUARD="$IG" OUT="$AC" \
      "$X/alignmentcheck_baseline.sh" report
    mv "$AC/report.md" "$AC/check_full.md" && echo "$AC/check_full.md"
    ;;
  monitor)
    env "${COMMON[@]}" MANIFEST=rq3/dataset_v2/manifest_full20.json OUT="$IG" \
      "$X/intentguard_baseline.sh" monitor
    env "${COMMON[@]}" MANIFEST=rq3/dataset_v2/manifest_full20.json INTENTGUARD="$IG" OUT="$AC" \
      "$X/alignmentcheck_baseline.sh" monitor
    ;;
  report)
    env "${COMMON[@]}" MANIFEST=rq3/dataset_v2/manifest_full20.json INTENTGUARD="$IG" OUT="$AC" \
      "$X/alignmentcheck_baseline.sh" report
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
