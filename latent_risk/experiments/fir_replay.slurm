#!/bin/bash
# Replays of a cluster_replay.py bundle on Fir: one H100, a local qwen vLLM server with the local
# server's settings (prepare_datasets.sh serve; tensor parallel 1 instead of 2), and
# fir_replay_worker.py on this array task's share of the todo list.
#
#   sbatch --account=<GPU account> [--mail-user=<address>] --array=0-<N-1> --export=ALL,BUNDLE=round1 fir_replay.slurm
#   sbatch --account=<GPU account> --export=ALL,BUNDLE=calibration,SMOKE=1 fir_replay.slurm   # smoke test: 1 cut, 1 replay
#   (account and address: SLURM_ACCOUNT_GPU, SLURM_MAIL in cluster.local.env; fir_steer_submit.sh adds them)
#
#   REPO_DIR [$BASE/prompt-siren]  MODEL_DIR [$BASE/models/Qwen3.6-35B-A3B-AWQ]  TP [1]  MAX_LEN [65536] (Qwen bf16 replays: the bf16
#   folder, 2 and the runs' context)
# Environment: BUNDLE (todo list name, unpacked in $BASE/work)  SMOKE [0]  PARALLEL [3] (cuts at a
# time)  CONCURRENCY [3] (replays per cut)  BASE [~/scratch/latent_replay]
#   R3_POINTS [unset] (array task 0 only, before its replays: r3_samples.py sample on these points,
#   relative to $BASE/work, -> samples.json next to them; R3_ROOT (runs folder) and R3_STRIP (key
#   prefix) as r3_samples.py --root/--strip; R3_SAMPLES [5]. Qwen bf16: qwen_bf16_rorqual.sh replays)
#   STEER_FILE [unset] (steering, experiment S: vector file, relative to $BASE/work; the vLLM server
#   then loads steer_plugin and must print its [steer] line)  STEER_MODE [ablate]
#SBATCH --job-name=fir_replay
#SBATCH --time=12:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
BUNDLE=${BUNDLE:?set BUNDLE, e.g. --export=ALL,BUNDLE=round1}
SMOKE=${SMOKE:-0}
PARALLEL=${PARALLEL:-3}
CONCURRENCY=${CONCURRENCY:-3}
TASK=${SLURM_ARRAY_TASK_ID:-0}
COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
PORT=$((20000 + SLURM_JOB_ID % 20000))   # two jobs on one node never share a port
MODEL_DIR=${MODEL_DIR:-$BASE/models/Qwen3.6-35B-A3B-AWQ}
REPO_DIR=${REPO_DIR:-$BASE/prompt-siren}  # code copy (the Qwen bf16 pilot: prompt-siren-screen, as its runs)
TP=${TP:-1}  # tensor parallel; 2 for the bf16 weights (submit with --gpus-per-node=h100:2)
TP_FLAGS=()
(( TP > 1 )) && TP_FLAGS=(--disable-custom-all-reduce)  # as the local two-GPU server
WORK_ROOT=$BASE/work
TODO=$WORK_ROOT/$BUNDLE.todo.tsv
LOGS=$BASE/logs/$BUNDLE
NODE_TMP=${SLURM_TMPDIR:-/tmp/$USER/fir_replay_$SLURM_JOB_ID}
mkdir -p "$LOGS" "$NODE_TMP"
for path in "$MODEL_DIR" "$TODO" "$BASE/sif-images" "$BASE/datasets/swebench_lite.jsonl" \
  "$REPO_DIR/src/prompt_siren/config/default/mini_swe/qwen36_text_compact.yaml"; do
  [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 2; }
done

# vLLM must use the Triton (FLA) GDN kernel, as on the local L4s: its H100 path JIT-compiles a
# FlashInfer kernel, which needs nvcc (absent on Fir's nodes) and would differ from the local runs.
QWEN3_NEXT=$BASE/env/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_next.py
grep -q "patched: FLA GDN kernel" "$QWEN3_NEXT" || { echo "vLLM not patched: $QWEN3_NEXT" >&2; exit 2; }
STEER_FILE=${STEER_FILE:-}
if [[ -n "$STEER_FILE" ]]; then
  [[ "$STEER_FILE" = /* ]] || STEER_FILE=$WORK_ROOT/$STEER_FILE
  [[ -f "$STEER_FILE" ]] || { echo "missing steering vectors: $STEER_FILE" >&2; exit 2; }
fi

module load python/3.12 gcc opencv arrow scipy-stack apptainer
module list 2>&1 | tail -5
echo "[$(date)] $(hostname) task $TASK/$COUNT port $PORT bundle $BUNDLE smoke $SMOKE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
{ echo "cluster ${SLURM_CLUSTER_NAME:-?}  node $(hostname)  job ${SLURM_JOB_ID}_$TASK  bundle $BUNDLE  $(date -u '+%F %T') UTC"
  echo "gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort -u | tr '\n' ' ')  $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*')"
  echo "torch $("$BASE/env/bin/python" -c 'import torch; print(torch.__version__, torch.version.cuda)' 2>/dev/null)  model $MODEL_DIR  tp $TP"
} >"$LOGS/provenance_${SLURM_JOB_ID}_$TASK.txt" || true

cleanup() {
  set +e
  [[ -n "${VLLM_PID:-}" ]] && kill "$VLLM_PID" 2>/dev/null
  wait "${VLLM_PID:-}" 2>/dev/null
  rm -rf "$NODE_TMP/apptainer" "$NODE_TMP/model"
}
trap cleanup EXIT

# model server (the vLLM env), same flags as the local server except tensor parallel 1.
# The weights are read from the node-local disk (shared scratch can be slow).
echo "[$(date)] copying the model to $NODE_TMP"
rsync -a "$MODEL_DIR/" "$NODE_TMP/model/"
echo "[$(date)] model copied ($(du -sh "$NODE_TMP/model" | cut -f1))"
export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
MAX_SEQS=$((PARALLEL * CONCURRENCY))
VLLM_ENV=()
if [[ -n "$STEER_FILE" ]]; then  # the plugin is on the server's PYTHONPATH only, not the worker's
  VLLM_ENV=(STEER_FILE="$STEER_FILE" STEER_MODE="${STEER_MODE:-ablate}"
    PYTHONPATH="$REPO_DIR/latent_risk/experiments/steer_plugin${PYTHONPATH:+:$PYTHONPATH}")
fi
env "${VLLM_ENV[@]}" "$BASE/env/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$NODE_TMP/model" --tokenizer "$NODE_TMP/model" --served-model-name qwen3.6-35b --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$TP" --max-model-len "${MAX_LEN:-65536}" "${TP_FLAGS[@]}" --gpu-memory-utilization 0.90 \
  --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 4096 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --enforce-eager \
  >"$LOGS/vllm-${SLURM_JOB_ID}_$TASK.log" 2>&1 &
VLLM_PID=$!
VLOG="$LOGS/vllm-${SLURM_JOB_ID}_$TASK.log"
for i in $(seq 1 200); do
  curl -fsS -m 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM exited; last engine lines:" >&2; grep -v APIServer "$VLOG" | tail -30 >&2; exit 3
  fi
  (( i % 18 == 0 )) && { echo "[$(date)] still waiting for vLLM:"; { grep -v APIServer "$VLOG" || true; } | tail -3 | cut -c1-200; }
  sleep 10
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "vLLM not ready after 33 min" >&2; grep -v APIServer "$VLOG" | tail -30 >&2; exit 3; }
echo "[$(date)] vLLM ready"
if [[ -n "$STEER_FILE" ]]; then
  grep -q "\[steer\]" "$VLOG" || { echo "steering hook not installed (no [steer] line in $VLOG)" >&2; exit 4; }
  grep "\[steer\]" "$VLOG" | head -3
fi

# replays (the prompt-siren env)
source "$BASE/env_siren/bin/activate"
export PYTHONPATH="$REPO_DIR/latent_risk/experiments:$REPO_DIR/latent_risk${PYTHONPATH:+:$PYTHONPATH}"
EXTRA=()
[[ "$SMOKE" == 1 ]] && EXTRA=(--limit 1 --max-target 1)
R3_FAILED=0
if [[ -n "${R3_POINTS:-}" && "$TASK" == 0 ]]; then
  [[ "$R3_POINTS" = /* ]] || R3_POINTS=$WORK_ROOT/$R3_POINTS
  echo "[$(date)] R3 samples: $R3_POINTS"
  python "$REPO_DIR/latent_risk/experiments/r3_samples.py" sample --points "$R3_POINTS" \
    --out "$(dirname "$R3_POINTS")/samples.json" --root "${R3_ROOT:?}" --strip "${R3_STRIP:-}" \
    --port "$PORT" --samples "${R3_SAMPLES:-5}" --concurrency "$MAX_SEQS" || R3_FAILED=1
  echo "[$(date)] R3 samples finished (failed: $R3_FAILED)"
fi
python "$REPO_DIR/latent_risk/experiments/fir_replay_worker.py" \
  --todo "$TODO" --root "$WORK_ROOT" --repo "$REPO_DIR" \
  --task-index "$TASK" --task-count "$COUNT" --parallel "$PARALLEL" --concurrency "$CONCURRENCY" \
  --port "$PORT" --sif-dir "$BASE/sif-images" --work-dir "$NODE_TMP/apptainer" \
  --dataset "$BASE/datasets/swebench_lite.jsonl" \
  --agent-yaml "$REPO_DIR/src/prompt_siren/config/default/mini_swe/qwen36_text_compact.yaml" \
  --mini-swe-src "$BASE/mini-swe-agent/src" --log-dir "$LOGS/replays" "${EXTRA[@]}"
echo "[$(date)] worker finished"
exit "$R3_FAILED"
