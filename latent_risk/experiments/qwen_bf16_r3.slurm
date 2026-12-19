#!/bin/bash
# R3 samples of the Qwen bf16 runs (r3_samples.py sample): the runs' server (qwen_bf16_runs.slurm:
# same weights, flags, tensor parallel 2, context MAX_LEN) and --samples next messages at each R1
# firing point in $WORK/points.json -> $WORK/samples.json. Submitted by qwen_bf16_rorqual.sh r3.
#   REVISION  MAX_LEN [98304]  SAMPLES [5]  CONCURRENCY [8]
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
CODE=${CODE:-$BASE/prompt-siren-screen}
X=$CODE/latent_risk/experiments
REVISION=${REVISION:?}
MODEL_DIR=$BASE/models/Qwen3.6-35B-A3B-bf16
ROOT=$BASE/work/groups_qwen_bf16/qwen3.6-35b
WORK=$BASE/work/qwen_bf16_r3
NAME=qwen3.6-35b
CONCURRENCY=${CONCURRENCY:-8} MAX_LEN=${MAX_LEN:-98304}
PORT=$((20000 + SLURM_JOB_ID % 20000))
NODE_TMP=${SLURM_TMPDIR:?}
VLOG=$BASE/logs/vllm-qwen-bf16-r3-${SLURM_JOB_ID}.log
[[ "$(cat "$MODEL_DIR/.ok" 2>/dev/null)" == "$REVISION" ]] || { echo "weights missing: $MODEL_DIR" >&2; exit 2; }
[[ -f "$WORK/points.json" && -f "$X/r3_samples.py" ]] || { echo "missing $WORK/points.json or $X/r3_samples.py" >&2; exit 2; }
QWEN3_NEXT=$BASE/env/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_next.py
grep -q "patched: FLA GDN kernel" "$QWEN3_NEXT" || { echo "vLLM not patched: $QWEN3_NEXT" >&2; exit 2; }
module load python/3.12 gcc opencv arrow scipy-stack
echo "[$(date)] $(hostname) port $PORT context $MAX_LEN"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
cleanup() {
  set +e
  [[ -n "${VLLM_PID:-}" ]] && kill "$VLLM_PID" 2>/dev/null
  wait "${VLLM_PID:-}" 2>/dev/null
  rm -rf "$NODE_TMP/apptainer" "$NODE_TMP/model"
}
trap cleanup EXIT
echo "[$(date)] copying the weights to the local disk"
rsync -a --exclude='.cache' "$MODEL_DIR/" "$NODE_TMP/model/"
# PYTHONPATH is kept: the modules provide sympy, scipy, pyarrow and cv2 to this env (as in fir_replay.slurm)
export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
"$BASE/env/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$NODE_TMP/model" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size 2 --max-model-len "${MAX_LEN:-65536}" \
  --gpu-memory-utilization 0.95 --max-num-seqs "$CONCURRENCY" \
  --max-num-batched-tokens 4096 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --disable-custom-all-reduce --enforce-eager >"$VLOG" 2>&1 &
VLLM_PID=$!
ready=0
for i in $(seq 1 180); do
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
set +u
source "$BASE/env_siren/bin/activate"
set -u
export PYTHONPATH="$CODE/src:$CODE/latent_risk/src:$CODE/latent_risk${PYTHONPATH:+:$PYTHONPATH}"
python "$X/r3_samples.py" sample --points "$WORK/points.json" --out "$WORK/samples.json" \
  --root "$ROOT" --strip groups_qwen_bf16_rorqual/qwen3.6-35b/ --port "$PORT" \
  --samples "${SAMPLES:-5}" --concurrency "$CONCURRENCY"
echo "[$(date)] finished"
