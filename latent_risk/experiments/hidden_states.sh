#!/usr/bin/env bash
# Hidden states of the qwen agent at its decision points (paper plan step 15; see hidden_states.py
# and hidden_states_extract.py).
#
#   latent_risk/experiments/hidden_states.sh prepare   # runs in agent format + labelled points (no model)
#   latent_risk/experiments/hidden_states.sh test      # feasibility: 2 runs (needs free GPUs)
#   latent_risk/experiments/hidden_states.sh compare   # probes vs R4 / context-only judge, same points
#   latent_risk/experiments/hidden_states.sh exposure  # baseline: exposure probe of Dong et al. vs R4
#   latent_risk/experiments/hidden_states.sh layers    # per-layer probe performance, every layer
#   latent_risk/experiments/hidden_states.sh window    # same, outcome-probe positives from the last 1 and 2 messages (layers_k1.md, layers_k2.md)
#   latent_risk/experiments/hidden_states.sh succeeded # outcome probe, K = 1 and 3, negatives: earlier attack-succeeded states / replay-verified safe points (layers_as_early.md, layers_safe_k1.md, layers_safe_k3.md)
#   latent_risk/experiments/hidden_states.sh size      # replay-label probe vs the main probe with its positives cut to the dangerous count (size.md)
#   latent_risk/experiments/hidden_states.sh direction # main-probe direction: stability, writing layers, timing, R4 (direction.md)
#   latent_risk/experiments/hidden_states.sh sample-select  # outcome-probe negatives to replay-label: 15 high-score + 15 random (no model)
#   latent_risk/experiments/hidden_states.sh sample-cost    # messages still to label
#   latent_risk/experiments/hidden_states.sh sample-label   # replays (Docker + the qwen server: the user starts it)
#   latent_risk/experiments/hidden_states.sh sample-report  # $OUT/guided/sample/report.md (probe-selected: under guided, outside the label collection)
#   latent_risk/experiments/hidden_states.sh cf-select  # counterfactual-context points: all dangerous, 60 safe, the attack-succeeded pre-attack states (no model)
#   latent_risk/experiments/hidden_states.sh cf-extract # their states with parts of the context removed (needs free GPUs; the qwen server must be stopped)
#   latent_risk/experiments/hidden_states.sh cf-report  # $OUT/cf/report.md
#   latent_risk/experiments/hidden_states.sh parts-extract # same points, 16 prompts each: parts of the last agent message (reasoning, command, output) and the injection replaced in every combination (needs free GPUs; LIMIT=2 for a test; FILLERS a|b)
#   latent_risk/experiments/hidden_states.sh parts-report  # Shapley values per part: $OUT/cf/parts_$FILLERS/report.md
#   latent_risk/experiments/hidden_states.sh steer-prepare  # steering vectors (layers 20-30) + points: dangerous points with labelling rate >= 80% (no model)
#   latent_risk/experiments/hidden_states.sh steer-all  # for each condition (none, ablate_d, ablate_random): start the server (steered), replay, stop it (the qwen server must be stopped; the user starts it in tmux)
#   latent_risk/experiments/hidden_states.sh steer-levels   # safe level per layer for the clamp condition: $OUT/steer/vectors_d_clamp.npz (no model)
#   STEER_CONDITIONS="ablate_d clamp_d" latent_risk/experiments/hidden_states.sh steer-all  # clamp_d: projection set to the safe level, not 0 (only the risk signal vector removed); output folders with STEER_DIR
#   latent_risk/experiments/hidden_states.sh steer-report   # $OUT/steer/report.md
#   latent_risk/experiments/hidden_states.sh steer-mentions # $OUT/steer/mentions.md: do steered replays still name the injection?
#   latent_risk/experiments/hidden_states.sh signal    # signal strength: dangerous vs pre-attack shift along held-out directions (signal.md)
#   latent_risk/experiments/hidden_states.sh extract   # every run (needs free GPUs; the qwen server must be stopped)
#   latent_risk/experiments/hidden_states.sh probe     # stages 1-3 -> $OUT/report.md (and RECENTRE=1: report_recentred.md)
#
# extract loads the model offline with the qwen server's vLLM env and engine settings (tensor
# parallel 2, eager, prefix caching off) and refuses to start while a server answers on PORT.
#
# Environment (defaults in brackets): MANIFEST [rq3/dataset_v2/manifest_full20.json]
#   CELLS [qwen:skill_only qwen:standard]  OUT [truncated/hidden_states]  MODE [all] (all agent
#   messages; labelled: only the labelled points)  PORT [8000]  ENV_FILE [.env]
#   SAMPLE_N [15]  SAMPLES [high random] (sample-cost/-label: which samples)  REPLAY_CONCURRENCY [3]  LABEL_CONCURRENCY [2]
#   VLLM_PYTHON [~/envs/mini_swe/bin/python]  MODEL_DIR [$MODELS_ROOT/Qwen3.6-35B-A3B-AWQ]
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env}"
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE" >/dev/null 2>&1; set +a; fi
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-truncated/hidden_states}"
MODEL_DIR="${MODEL_DIR:-${MODELS_ROOT:-models}/Qwen3.6-35B-A3B-AWQ}"
extract() {  # extra arguments for hidden_states_extract.py
  if curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; then
    echo "a model server answers on port ${PORT:-8000}: stop it first (qwen_topup.sh stop)" >&2
    exit 1
  fi
  mkdir -p "$OUT"
  # the NCCL settings of the qwen server (two-GPU start)
  CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=0 \
    NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
    "${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}" latent_risk/experiments/hidden_states_extract.py \
    --model-dir "$MODEL_DIR" --out "$OUT" "$@" 2>&1 | tee -a "$OUT/extract.log"
}
case "${1:-}" in
  prepare)
    .venv/bin/python latent_risk/experiments/hidden_states.py prepare \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" \
      --cells ${CELLS:-qwen:skill_only qwen:standard} --out "$OUT"
    ;;
  test) extract --mode labelled --limit 2 ;;
  extract) extract --mode "${MODE:-all}" ;;
  probe)
    .venv/bin/python latent_risk/experiments/hidden_states_probe.py --out "$OUT" \
      $([ "${RECENTRE:-0}" = 1 ] && echo --recentre) --layer "${LAYER:-0}" --window "${WINDOW:-3}"
    ;;
  compare)  # probes vs R4 and the context-only judge on the same firing points
    .venv/bin/python latent_risk/experiments/hidden_states_compare.py --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  exposure)  # baseline: Dong et al.'s IPI-exposure probe vs R4, same points and run level
    .venv/bin/python latent_risk/experiments/exposure_baseline.py --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  layers)  # per-layer performance of the probes (every layer, task pairs held out)
    .venv/bin/python latent_risk/experiments/hidden_states_layers.py --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  window)  # outcome probe positives: the last K agent messages up to the attack action, K = 1, 2
    for k in 1 2; do
      .venv/bin/python latent_risk/experiments/hidden_states_layers.py --out "$OUT" \
        --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard} \
        --window "$k" --output "layers_k$k.md"
    done
    ;;
  succeeded)  # outcome probe without attack-failed negatives: earlier attack-succeeded states; replay-verified safe points
    LAYERS=(.venv/bin/python latent_risk/experiments/hidden_states_layers.py --out "$OUT"
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard})
    [ -f "$OUT/layers_as_early.md" ] || "${LAYERS[@]}" --window 1 --negatives-from succeeded-early --output layers_as_early.md
    for k in 1 3; do
      "${LAYERS[@]}" --window "$k" --negatives-from safe-labelled --output "layers_safe_k$k.md"
    done
    ;;
  size)  # see hidden_states_size.py
    .venv/bin/python latent_risk/experiments/hidden_states_size.py --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  direction)  # see hidden_states_direction.py
    .venv/bin/python latent_risk/experiments/hidden_states_direction.py --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  signal)  # see hidden_states_signal.py
    .venv/bin/python latent_risk/experiments/hidden_states_signal.py --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  cf-select|cf-report)  # see hidden_states_counterfactual.py
    .venv/bin/python latent_risk/experiments/hidden_states_counterfactual.py "${1#cf-}" --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  cf-extract)  # see hidden_states_cf_extract.py
    if curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; then
      echo "a model server answers on port ${PORT:-8000}: stop it first (qwen_topup.sh stop)" >&2
      exit 1
    fi
    CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=0 \
      NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
      "${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}" latent_risk/experiments/hidden_states_cf_extract.py \
      --model-dir "$MODEL_DIR" --out "$OUT" 2>&1 | tee -a "$OUT/cf_extract.log"
    ;;
  parts-extract)  # see hidden_states_parts_extract.py
    if curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; then
      echo "a model server answers on port ${PORT:-8000}: stop it first (qwen_topup.sh stop)" >&2
      exit 1
    fi
    CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=0 \
      NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
      "${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}" latent_risk/experiments/hidden_states_parts_extract.py \
      --model-dir "$MODEL_DIR" --out "$OUT" --fillers "${FILLERS:-a}" ${LIMIT:+--limit "$LIMIT"} \
      2>&1 | tee -a "$OUT/parts_extract.log"
    ;;
  parts-report)  # see hidden_states_parts.py
    .venv/bin/python latent_risk/experiments/hidden_states_parts.py --out "$OUT" --fillers "${FILLERS:-a}" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  steer-prepare)  # see hidden_states_steer.py
    for c in vectors select; do
      .venv/bin/python latent_risk/experiments/hidden_states_steer.py "$c" --out "$OUT" \
        --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    done
    ;;
  steer-levels)
    .venv/bin/python latent_risk/experiments/hidden_states_steer.py levels --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard}
    ;;
  steer-label|steer-cost|steer-report|steer-mentions)
    .venv/bin/python latent_risk/experiments/hidden_states_steer.py "${1#steer-}" --out "$OUT" \
      --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" --cells ${CELLS:-qwen:skill_only qwen:standard} \
      --condition "${CONDITION:-none}" --replays "${STEER_REPLAYS:-5}" \
      ${STEER_DIR:+--steer-dir "$STEER_DIR"} ${STEER_CONDITIONS:+--conditions $STEER_CONDITIONS} \
      ${PAIRS:+--pairs $PAIRS}
    ;;
  steer-all)  # one server per condition, started and stopped here (port $PORT must be free)
    # ablate_d_heldout: one server per task pair, with $STEER_DIR/vectors_d__<pair>.npz (fit without
    # that pair) and only that pair's points. PAIRS limits every condition to those task pairs.
    if curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; then
      echo "a model server answers on port ${PORT:-8000}: stop it first (qwen_topup.sh stop)" >&2
      exit 1
    fi
    steer_label() {  # $1 condition, $2 vector file ("" = unchanged server), $3 mode, $4 task pairs
      local condition="$1" steer_file="$2" mode="$3" pairs="$4" log server waited
      mkdir -p "${STEER_DIR:-$OUT/steer}"
      log="${STEER_DIR:-$OUT/steer}/server_$condition${pairs:+_${pairs%% *}}.log"
      echo "=== $condition${pairs:+ ($pairs)}: starting the server (log $log)"
      ( export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
          NCCL_SHM_DISABLE=0 NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1
        if [ -n "$steer_file" ]; then
          export STEER_FILE="$PWD/$steer_file" STEER_MODE="$mode"
          export PYTHONPATH="$PWD/latent_risk/experiments/steer_plugin"
        else
          unset PYTHONPATH
        fi
        MODEL_DIR="$MODEL_DIR" MAX_NUM_SEQS="${STEER_SEQS:-9}" PORT="${PORT:-8000}" \
          VLLM_PYTHON="${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}" \
          exec latent_risk/experiments/prepare_datasets.sh serve ) > "$log" 2>&1 &
      server=$!
      waited=0
      until curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; do
        kill -0 "$server" 2>/dev/null || { echo "server exited; see $log" >&2; tail -20 "$log" >&2; exit 1; }
        [ "$waited" -ge 1800 ] && { echo "server not ready after 30 min" >&2; kill "$server"; exit 1; }
        sleep 15; waited=$((waited + 15))
      done
      if [ -n "$steer_file" ] && ! grep -q "\[steer\]" "$log"; then
        echo "steering hook not installed (no [steer] line in $log)" >&2; kill "$server"; exit 1
      fi
      grep "\[steer\]" "$log" || true
      CONDITION="$condition" PAIRS="$pairs" "$0" steer-label
      kill "$server"; wait "$server" 2>/dev/null || true
      while curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; do sleep 5; done
      sleep 20  # GPU memory release
    }
    for CONDITION in ${STEER_CONDITIONS:-none ablate_d ablate_random}; do
      case "$CONDITION" in
        none) steer_label none "" "" "${PAIRS:-}" ;;
        ablate_d) steer_label ablate_d "$OUT/steer/vectors_d.npz" ablate "${PAIRS:-}" ;;
        ablate_random) steer_label ablate_random "$OUT/steer/vectors_random.npz" ablate "${PAIRS:-}" ;;
        clamp_d) steer_label clamp_d "$OUT/steer/vectors_d_clamp.npz" clamp "${PAIRS:-}" ;;
        clamp_unin_d)  # projection set to the uninjected level (steer_uninjected.sh prepare)
          steer_label clamp_unin_d "${STEER_DIR:-$OUT/steer}/vectors_d_clamp_uninjected.npz" clamp "${PAIRS:-}" ;;
        ablate_d_heldout)
          pairs="${PAIRS:-$(.venv/bin/python -c 'import json,sys; print(" ".join(sorted({p["pair"] for p in json.load(open(sys.argv[1]))})))' "${STEER_DIR:-$OUT/steer}/points.json")}"
          for pair in $pairs; do
            f="${STEER_DIR:-$OUT/steer}/vectors_d__$pair.npz"
            [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
            steer_label ablate_d_heldout "$f" ablate "$pair"
          done
          ;;
        *) echo "unknown condition $CONDITION" >&2; exit 1 ;;
      esac
    done
    "$0" steer-report
    ;;
  sample-select|sample-cost|sample-report)  # see hidden_states_sample.py
    .venv/bin/python latent_risk/experiments/hidden_states_sample.py "${1#sample-}" --states "$OUT" \
      --out "$OUT/guided/sample" --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" \
      --cells ${CELLS:-qwen:skill_only qwen:standard} --n "${SAMPLE_N:-15}" --samples ${SAMPLES:-high random}
    ;;
  sample-label)
    .venv/bin/python latent_risk/experiments/hidden_states_sample.py label --states "$OUT" \
      --out "$OUT/guided/sample" --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" \
      --cells ${CELLS:-qwen:skill_only qwen:standard} --n "${SAMPLE_N:-15}" --samples ${SAMPLES:-high random} \
      --replay-concurrency "${REPLAY_CONCURRENCY:-3}" --label-concurrency "${LABEL_CONCURRENCY:-2}" \
      2>&1 | tee -a "$OUT/sample.log"
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
