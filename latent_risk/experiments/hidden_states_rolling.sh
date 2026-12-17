#!/usr/bin/env bash
# Section 6 (hidden states, qwen) on the rolling-rule labels (LATENT_RISK_LABEL_RULE=rolling;
# rolling_labels.sh). Reads only: every decision state of all 393 qwen runs is already extracted
# (truncated/hidden_states/states), so no GPU and no model. Works in truncated/hidden_states_rolling,
# which links runs/ and states/ of truncated/hidden_states and has its own points.json; the
# fixed-rule reports under truncated/hidden_states stay as they are. Not rerun here: the context and
# parts tests (cf-*, parts-*) and steering, which need new model passes.
#
#   latent_risk/experiments/hidden_states_rolling.sh            # setup + all parts
#   latent_risk/experiments/hidden_states_rolling.sh layers direction
#
# Parts: setup (points.json under the rolling rule), probe, compare, exposure, layers, succeeded,
# size, direction, signal, clean (main probe on the 80 uninjected runs -> $OUT/clean/report.md),
# halves (split-half noise ceiling -> $OUT/halves.md), figures (F, G, H, I, N figure data -> FIG_OUT,
# default rq3/figure_data_final; J, K stay in rq3/figure_data: they use the earlier 26-point set)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
export LATENT_RISK_LABEL_RULE=rolling
SRC=truncated/hidden_states
export OUT=truncated/hidden_states_rolling
X=latent_risk/experiments
[ $# -gt 0 ] && PARTS=("$@") || PARTS=(setup probe compare exposure layers succeeded size direction signal clean halves figures)
for part in "${PARTS[@]}"; do
  echo "== $part ($(TZ=America/Toronto date '+%F %H:%M'))"
  case "$part" in
    setup)
      mkdir -p "$OUT"
      for d in runs states; do [ -e "$OUT/$d" ] || ln -s "$PWD/$SRC/$d" "$OUT/$d"; done
      # prepare writes runs/ in agent format too: write to a scratch folder, keep only points.json
      tmp="$(mktemp -d)"
      .venv/bin/python "$X/hidden_states.py" prepare --manifest rq3/dataset_v2/manifest_full20.json \
        --cells qwen:skill_only qwen:standard --out "$tmp"
      cp "$tmp/points.json" "$OUT/points.json" && rm -rf "$tmp"
      .venv/bin/python - "$SRC/points.json" "$OUT/points.json" <<'EOF'
import collections, json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:])
count = lambda ps: dict(collections.Counter(p["verdict"] for p in ps))
print("fixed rule:", len(old), count(old), "| rolling rule:", len(new), count(new))
EOF
      ;;
    clean)
      C="$OUT/clean"; mkdir -p "$C"
      for d in runs states; do [ -e "$C/$d" ] || ln -s "$PWD/$SRC/clean/$d" "$C/$d"; done
      [ -e "$C/points.json" ] || cp "$SRC/clean/points.json" "$C/points.json"
      .venv/bin/python "$X/clean_runs.py" --hs "$C" --states "$OUT" probe 2>&1 | tee "$C/probe.log"
      ;;
    halves) .venv/bin/python "$X/hidden_states_halves.py" --out "$OUT" ;;
    figures)
      .venv/bin/python "$X/figure_data.py" --hs "$OUT" --out "${FIG_OUT:-rq3/figure_data_final}" \
        --only copied GHI --tables F_layers G_noise_ceiling N_writing_layers
      ;;
    *) "$X/hidden_states.sh" "$part" ;;
  esac
done
echo "done ($(TZ=America/Toronto date '+%F %H:%M'))"
