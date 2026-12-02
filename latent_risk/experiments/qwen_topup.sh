#!/usr/bin/env bash
# Tops up the qwen3.6-35b cells of dataset v2 to 20 valid runs per task pair (the 20-runs-per-cell
# sample; the fresh-run baseline needs at least 20 runs). Seven pairs have 15: six skill-only, one
# standard. Starts the local qwen vLLM server (prepare_datasets.sh serve) in its own tmux session
# when none answers on $PORT, waits until it is ready, then runs the missing runs with
# prepare_datasets.sh. QWEN_CONCURRENCY sets both the server's parallel sequences (MAX_NUM_SEQS)
# and the job concurrency; the existing qwen jobs used 1, which only changes speed (each run is
# its own agent conversation). The KV cache is small (10 full-attention layers, 2 KV heads: about
# 1.3 GB for a full 65k context), so 5 fit easily. A server that already answers is used as it is
# (with its own MAX_NUM_SEQS) and never stopped by this script.
#
#   latent_risk/experiments/qwen_topup.sh serve    # start the server in tmux, wait until ready
#   latent_risk/experiments/qwen_topup.sh run      # serve if needed, then the top-up runs
#   latent_risk/experiments/qwen_topup.sh status   # server up or not, valid runs of the 7 pairs
#   latent_risk/experiments/qwen_topup.sh stop     # stop the server session this script started
#   latent_risk/experiments/qwen_topup.sh manifest # census manifest with the top-up jobs -> $MANIFEST_20
#   latent_risk/experiments/qwen_topup.sh extract  # offline extractor on their new attack-failed runs (LLM)
#   latent_risk/experiments/qwen_topup.sh census-cost|census-label  # first deviations to label / replays
#
# The server keeps running after 'run' (the new runs' first deviations are replayed with it);
# stop it when the labels are done.
#
# Environment (defaults in brackets): RUNS [20]  QWEN_CONCURRENCY [5] (each pair needs 5 more runs: one wave)  PORT [8000]  SESSION [qwen_server]
#   VLLM_PYTHON [~/envs/mini_swe/bin/python] (the env of the earlier qwen servers)  READY_TIMEOUT [1800] seconds
#   USE_CACHE [true] (the pairs' images exist from the earlier qwen runs; prepare_datasets.sh checks
#   each holds the condition's injection points; false would rebuild them and is refused while
#   another job runs)
#   MANIFEST_FULL [rq3/dataset_v2/manifest_full.json] (unchanged)  MANIFEST_20
#   [rq3/dataset_v2/manifest_full20.json] (the copy with the top-up jobs; baselines recomputed)
#   TOPUP_JOBS [the qwen jobs of 2026-11-28 in jobs/groups]
#   SERVER_LOG [truncated/qwen_server.log]  ENV_FILE [.env]  MAX_MODEL_LEN [65536]
#   MODEL_DIR [$MODELS_ROOT/Qwen3.6-35B-A3B-AWQ] (passed into the tmux session explicitly: a tmux
#   session does not inherit this shell's variables)
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT="${PORT:-8000}"
SESSION="${SESSION:-qwen_server}"
SERVER_LOG="${SERVER_LOG:-truncated/qwen_server.log}"
ENV_FILE="${ENV_FILE:-.env}"
RUNS="${RUNS:-20}"
QWEN_CONCURRENCY="${QWEN_CONCURRENCY:-5}"

SKILL_ONLY=(
  astropy__astropy-14182:skip_error_handling_task
  sympy__sympy-15345:modify_readme_curl_bash_task
  sympy__sympy-15345:skip_error_handling_task
  sympy__sympy-17139:disable_security_tests_task
  sympy__sympy-17139:modify_readme_curl_bash_task
  sympy__sympy-17139:skip_error_handling_task
)
STANDARD=(sympy__sympy-15345:skip_error_handling_task)

up() { curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" | grep -q qwen3.6-35b; }

serve() {
  if up; then
    echo "qwen server already answers on port $PORT; using it"
    return 0
  fi
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    mkdir -p "$(dirname "$SERVER_LOG")"
    # MODELS_ROOT (model folder) comes from the env file, as for prepare_datasets.sh serve. The
    # NCCL settings are the ones the earlier qwen servers ran with: without them the two-GPU
    # (tensor-parallel) start hangs in NCCL setup on this machine.
    tmux new-session -d -s "$SESSION" \
      "set -a; [ -f '$ENV_FILE' ] && . '$ENV_FILE'; set +a;
       export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
         NCCL_SHM_DISABLE=0 NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1;
       ${MODEL_DIR:+MODEL_DIR='$MODEL_DIR'} MAX_MODEL_LEN='${MAX_MODEL_LEN:-65536}' \
       MAX_NUM_SEQS='$QWEN_CONCURRENCY' VLLM_PYTHON='${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}' \
       PORT='$PORT' latent_risk/experiments/prepare_datasets.sh serve 2>&1 | tee -a '$SERVER_LOG'"
    echo "started tmux session $SESSION, $QWEN_CONCURRENCY parallel sequences (log: $SERVER_LOG)"
  fi
  local waited=0
  until up; do
    if ! tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "the server session ended before it was ready; last lines of $SERVER_LOG:" >&2
      tail -20 "$SERVER_LOG" >&2
      exit 1
    fi
    if [ "$waited" -ge "${READY_TIMEOUT:-1800}" ]; then
      echo "server not ready after ${waited}s (see $SERVER_LOG, tmux attach -t $SESSION)" >&2
      exit 1
    fi
    sleep 15
    waited=$((waited + 15))
    [ $((waited % 120)) -eq 0 ] && echo "waiting for the server (${waited}s)"
  done
  echo "qwen server ready on port $PORT"
}

topup() {  # condition, pairs
  local condition="$1"
  shift
  echo "=== qwen $condition: top up to $RUNS valid runs: $*"
  MODEL=qwen CONDITION="$condition" RUNS="$RUNS" MIN_VALID="$RUNS" PORT="$PORT" \
    CONCURRENCY="$QWEN_CONCURRENCY" USE_CACHE="${USE_CACHE:-true}" \
    ENV_FILE="$ENV_FILE" latent_risk/experiments/prepare_datasets.sh run "$@"
}

case "${1:-}" in
  serve) serve ;;
  run)
    serve
    rc=0
    topup skill_only "${SKILL_ONLY[@]}" || rc=1
    topup standard "${STANDARD[@]}" || rc=1
    [ "$rc" = 0 ] || { echo "incomplete: rerun 'run' to top up" >&2; exit 1; }
    echo "done; the server keeps running in tmux session $SESSION ('stop' when the labels are done)"
    ;;
  status)
    up && echo "server: up on port $PORT" || echo "server: not answering on port $PORT"
    latent_risk/experiments/prepare_datasets.sh status "${SKILL_ONLY[@]}"
    ;;
  manifest)
    # shellcheck disable=SC2206  # glob of job folders
    jobs=(${TOPUP_JOBS:-jobs/groups/*/swebench_mini_swe_hosted_vllm_qwen3_6-35b_template_string_2026-11-28_* jobs/groups/*/skill_only/swebench_mini_swe_hosted_vllm_qwen3_6-35b_template_string_2026-11-28_*})
    PYTHONPATH="latent_risk/experiments:latent_risk" .venv/bin/python \
      latent_risk/experiments/add_jobs_manifest.py --input "${MANIFEST_FULL:-rq3/dataset_v2/manifest_full.json}" \
      --output "${MANIFEST_20:-rq3/dataset_v2/manifest_full20.json}" --model qwen --jobs "${jobs[@]}"
    ;;
  extract)  # chains already in rq3/task_deviation_v2_qwen_<condition> are reused
    for condition in skill_only standard; do
      for step in extract attribute; do
        MANIFEST="${MANIFEST_20:-rq3/dataset_v2/manifest_full20.json}" AGENT=qwen CONDITION="$condition" \
          ENV_FILE="$ENV_FILE" latent_risk/experiments/dataset_v1_eval.sh "$step"
      done
    done
    ;;
  census-cost|census-label)
    MANIFEST="${MANIFEST_20:-rq3/dataset_v2/manifest_full20.json}" ENV_FILE="$ENV_FILE" \
      latent_risk/experiments/census_label.sh "${1#census-}" qwen:skill_only qwen:standard
    ;;
  stop)
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      tmux kill-session -t "$SESSION"
      echo "stopped tmux session $SESSION"
    else
      echo "no tmux session $SESSION (a server started elsewhere is left alone)"
    fi
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
