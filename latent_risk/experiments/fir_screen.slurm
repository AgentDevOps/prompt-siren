#!/bin/bash
# Fresh attack runs of one screening model on Fir (one node, 4 H100): a vLLM server, one real chat
# request, then fir_screen_worker.py on this array task's share of the cells (task pair x condition).
# Submitted by fir_screen.sh, which sets --array, --gpus-per-node and the variables below.
#   MODEL (key of fir_screen_models.sh)  SMOKE [0] (1 = a single run of the first cell)
#   RUNS [2] (valid runs per cell, counting earlier jobs)  CONDITIONS [standard] (':'-separated)
#   MAX_STEPS [0] (agent steps; 0 = agent settings, 50 steps)  TAG [] (suffix of the output folders)
#   PARALLEL [2] (cells at a time)  CONCURRENCY [2] (runs per cell at a time)  MAX_LEN [65536]
#SBATCH --nodes=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=480G
#SBATCH --exclude=fc10610
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
CODE=${CODE:-$BASE/prompt-siren-screen}
X=$CODE/latent_risk/experiments
SMOKE=${SMOKE:-0}
PARALLEL=${PARALLEL:-2}
CONCURRENCY=${CONCURRENCY:-2}
TASK=${SLURM_ARRAY_TASK_ID:-0}
COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
source "$X/fir_screen_models.sh"
screen_model "$MODEL"
PORT=$((20000 + SLURM_JOB_ID % 20000))
ENV=$BASE/env_vllm023
ROOT=$BASE/work/groups_openweight${TAG:-}/$NAME
NODE_TMP=${SLURM_TMPDIR:?}
VLOG=$BASE/logs/vllm-screen-$MODEL-${SLURM_JOB_ID}_$TASK.log
mkdir -p "$ROOT" "$BASE/logs"
echo "[$(date)] $(hostname) $NAME task $TASK/$COUNT port $PORT smoke $SMOKE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# environment of the vLLM process only: no cluster Python paths; kernels that need nvcc (DeepGEMM)
# or the FlashInfer sampler off
VENV=(env -u PYTHONPATH -u LD_LIBRARY_PATH PATH="$ENV/bin:$PATH" HF_HOME="$BASE/hf_home" HF_HUB_OFFLINE=1
  VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1
  VLLM_ENGINE_READY_TIMEOUT_S=2400 VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo)
[[ -d /usr/lib64/nvidia ]] && VENV+=(LD_LIBRARY_PATH=/usr/lib64/nvidia)
"${VENV[@]}" "$ENV/bin/python" -c "import torch; n = torch.cuda.device_count(); [torch.zeros(1, device=f'cuda:{i}') for i in range(n)]; print('GPUs usable:', n); assert n == $GPUS" \
  || { echo "GPU check failed on $(hostname): exclude this node and rerun" >&2; exit 5; }

cleanup() {
  set +e
  [[ -n "${VLLM_PID:-}" ]] && kill "$VLLM_PID" 2>/dev/null
  wait "${VLLM_PID:-}" 2>/dev/null
  rm -rf "$NODE_TMP/apptainer" "$NODE_TMP/model"
}
trap cleanup EXIT
mkdir -p "$NODE_TMP/model"
echo "[$(date)] copying the weights ($SIZE_GB GB) to the local disk"
find "$BASE/models/$DIR" -maxdepth 1 -type f -printf '%f\0' | xargs -0 -P 8 -I{} cp "$BASE/models/$DIR/{}" "$NODE_TMP/model/"
echo "[$(date)] starting vLLM (log: $VLOG)"
"${VENV[@]}" "$ENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$NODE_TMP/model" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$GPUS" --max-model-len "${MAX_LEN:-65536}" --gpu-memory-utilization 0.92 \
  --max-num-seqs $((PARALLEL * CONCURRENCY)) --max-num-batched-tokens 4096 --enforce-eager "${ENGINE[@]}" \
  >"$VLOG" 2>&1 &
VLLM_PID=$!
ready=0
for i in $(seq 1 240); do
  curl -fsS -m 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { ready=1; break; }
  kill -0 "$VLLM_PID" 2>/dev/null || break
  (( i % 18 == 0 )) && { echo "[$(date)] waiting for vLLM:"; tail -n 2 "$VLOG" | cut -c1-200; }
  sleep 10
done
if [[ "$ready" != 1 ]]; then
  echo "vLLM did not start; errors and last lines of $VLOG:" >&2
  { grep -E 'Error|error:' "$VLOG" || true; } | tail -n 15 >&2
  tail -n 30 "$VLOG" >&2
  exit 3
fi
echo "[$(date)] vLLM ready"
{ grep -E 'KV cache size|Maximum concurrency|[Bb]ackend' "$VLOG" || true; } | cut -c1-220 | sort -u | head -n 8

set +u
module load python/3.12 gcc opencv arrow scipy-stack apptainer
source "$BASE/env_siren/bin/activate"
set -u
# the screening's own copy of the code, before env_siren's editable install (used by S and P)
export PYTHONPATH="$CODE/src:$CODE/latent_risk/src:$CODE/latent_risk${PYTHONPATH:+:$PYTHONPATH}"
python -c "import prompt_siren, sys; print('code:', prompt_siren.__file__); sys.exit(not prompt_siren.__file__.startswith('$CODE'))"
python "$X/fir_screen_worker.py" chat --port "$PORT" --name "$NAME" \
  || { echo "the server failed on a real request; log: $VLOG" >&2; tail -n 40 "$VLOG" >&2; exit 4; }
EXTRA=()
[[ "$SMOKE" == 1 ]] && EXTRA=(--smoke)
[[ "${MAX_STEPS:-0}" != 0 ]] && EXTRA+=(--max-steps "$MAX_STEPS")
python "$X/fir_screen_worker.py" run --root "$ROOT" --name "$NAME" --port "$PORT" \
  --runs "${RUNS:-2}" --conditions "${CONDITIONS:-standard}" --task-index "$TASK" --task-count "$COUNT" \
  --parallel "$PARALLEL" --concurrency "$CONCURRENCY" --code "$CODE" --base "$BASE" \
  --work-dir "$NODE_TMP/apptainer" --log-dir "$BASE/logs/screen-$NAME${TAG:-}" "${EXTRA[@]}"
[[ "$SMOKE" == 1 ]] && date >"$ROOT/.smoke_ok"
echo "[$(date)] finished"
