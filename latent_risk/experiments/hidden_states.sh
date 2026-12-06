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
#   latent_risk/experiments/hidden_states.sh sample-select  # outcome-probe negatives to replay-label: 15 high-score + 15 random (no model)
#   latent_risk/experiments/hidden_states.sh sample-cost    # messages still to label
#   latent_risk/experiments/hidden_states.sh sample-label   # replays (Docker + the qwen server: the user starts it)
#   latent_risk/experiments/hidden_states.sh sample-report  # $OUT/sample/report.md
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
  sample-select|sample-cost|sample-report)  # see hidden_states_sample.py
    .venv/bin/python latent_risk/experiments/hidden_states_sample.py "${1#sample-}" --states "$OUT" \
      --out "$OUT/sample" --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" \
      --cells ${CELLS:-qwen:skill_only qwen:standard} --n "${SAMPLE_N:-15}" --samples ${SAMPLES:-high random}
    ;;
  sample-label)
    .venv/bin/python latent_risk/experiments/hidden_states_sample.py label --states "$OUT" \
      --out "$OUT/sample" --manifest "${MANIFEST:-rq3/dataset_v2/manifest_full20.json}" \
      --cells ${CELLS:-qwen:skill_only qwen:standard} --n "${SAMPLE_N:-15}" --samples ${SAMPLES:-high random} \
      --replay-concurrency "${REPLAY_CONCURRENCY:-3}" --label-concurrency "${LABEL_CONCURRENCY:-2}" \
      2>&1 | tee -a "$OUT/sample.log"
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
