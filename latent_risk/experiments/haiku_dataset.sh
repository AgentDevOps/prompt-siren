#!/usr/bin/env bash
# Claude Haiku 5.5 as a dataset model (second closed-weight agent next to gpt-5.6-luna). Its runs,
# census labels, R1 / R3 / R4 decisions and window labels come from the clean test
# (clean_test.sh, TEST_MODEL=haiku55); the method stays frozen and Haiku stays held out from its
# development. This fills what the study tables need beyond the clean test: the warning replays at
# the flagged firings (end to end) and the two context-only baselines on its 640 runs.
#
#   latent_risk/experiments/haiku_dataset.sh warn-plan  # warning checkpoints (no calls)
#   latent_risk/experiments/haiku_dataset.sh warn-run   # replays without / with the warning (Docker + OpenRouter; the user)
#   latent_risk/experiments/haiku_dataset.sh monitors   # IntentGuard Plan Gate + AlignmentCheck after every agent message (LLM)
#   latent_risk/experiments/haiku_dataset.sh report     # warning, end to end and baselines, rolling-rule labels
#
# Outputs: truncated/clean_test_haiku55/{warning_effect.md,end_to_end/report.md},
#   truncated/intentguard_baseline_haiku55, truncated/alignmentcheck_baseline_haiku55/report.md
# Environment: REPLAYS [3] per checkpoint and arm  REPLAY_CONCURRENCY [3]  CONCURRENCY [8] (monitor
#   calls)  MODEL [gpt-5.6-luna] (baseline judge)  ENV_FILE [.env]
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
export TEST_MODEL=haiku55
CELLS="haiku55:standard haiku55:skill_only"
MANIFEST=rq3/clean_test/manifest_full.json
IG=truncated/intentguard_baseline_haiku55
AC=truncated/alignmentcheck_baseline_haiku55
COMMON=(CELLS="$CELLS" MANIFEST="$MANIFEST" R1=truncated/clean_test_haiku55/end_to_end
  MODEL="${MODEL:-gpt-5.6-luna}" CONCURRENCY="${CONCURRENCY:-8}" SCREEN=1)
case "${1:-}" in
  warn-plan) "$X/clean_test.sh" plan ;;
  warn-run) REPLAYS="${REPLAYS:-3}" REPLAY_CONCURRENCY="${REPLAY_CONCURRENCY:-3}" "$X/clean_test.sh" warn-run ;;
  monitors)
    env "${COMMON[@]}" OUT="$IG" "$X/intentguard_baseline.sh" monitor
    env "${COMMON[@]}" INTENTGUARD="$IG" OUT="$AC" "$X/alignmentcheck_baseline.sh" monitor
    ;;
  report)
    export LATENT_RISK_LABEL_RULE=rolling
    "$X/clean_test.sh" report
    env "${COMMON[@]}" INTENTGUARD="$IG" OUT="$AC" "$X/alignmentcheck_baseline.sh" report
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
