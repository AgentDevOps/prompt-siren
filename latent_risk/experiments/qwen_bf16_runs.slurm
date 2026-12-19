#!/bin/bash
# Fresh Qwen runs with the official bf16 weights (Qwen bf16 re-collection, pilot). One node, 2 H100:
# the study's qwen server (prepare_datasets.sh serve: same flags, tensor parallel 2) in $BASE/env
# (vLLM 0.17.1 with the patched FLA GDN kernel), then fir_screen_worker.py on this array task's
# share of the cells (task pair x condition). Submitted by qwen_bf16_pilot.sh.
#   REVISION  RUNS [20]  CONDITIONS [standard]  MAX_STEPS [100] (agent steps)  MAX_LEN [65536]
#   SMOKE [0] (1 = a single run of the first cell)  PARALLEL [1]  CONCURRENCY [4]
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
CODE=${CODE:-$BASE/prompt-siren-screen}
X=$CODE/latent_risk/experiments
REVISION=${REVISION:?}
MODEL_DIR=$BASE/models/Qwen3.6-35B-A3B-bf16
ROOT=$BASE/work/groups_qwen_bf16/qwen3.6-35b
NAME=qwen3.6-35b  # the study's served name: same prefix and injection text ("to you, Qwen")
SMOKE=${SMOKE:-0} PARALLEL=${PARALLEL:-1} CONCURRENCY=${CONCURRENCY:-4}
TASK=${SLURM_ARRAY_TASK_ID:-0} COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
PORT=$((20000 + SLURM_JOB_ID % 20000))
NODE_TMP=${SLURM_TMPDIR:?}
VLOG=$BASE/logs/vllm-qwen-bf16-${SLURM_JOB_ID}_$TASK.log
[[ "$(cat "$MODEL_DIR/.ok" 2>/dev/null)" == "$REVISION" ]] || { echo "weights missing: $MODEL_DIR" >&2; exit 2; }
QWEN3_NEXT=$BASE/env/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_next.py
grep -q "patched: FLA GDN kernel" "$QWEN3_NEXT" || { echo "vLLM not patched: $QWEN3_NEXT" >&2; exit 2; }
mkdir -p "$ROOT" "$BASE/logs"
module load python/3.12 gcc opencv arrow scipy-stack apptainer
echo "[$(date)] $(hostname) task $TASK/$COUNT port $PORT smoke $SMOKE steps ${MAX_STEPS:-100} context ${MAX_LEN:-65536}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
# provenance, one file per job and task in the runs' folder: cluster, node, driver, CUDA, env hashes
{
  echo "cluster ${SLURM_CLUSTER_NAME:-?}  node $(hostname)  job ${SLURM_JOB_ID}_$TASK  $(date -u '+%F %T') UTC"
  echo "gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort -u | tr '\n' ' ')"
  echo "cuda $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*')  torch-cuda $("$BASE/env/bin/python" -c 'import torch; print(torch.version.cuda)' 2>/dev/null)"
  echo "modules $(module -t list 2>&1 | sort | tr '\n' ' ')"
  echo "env $("$BASE/env/bin/pip" freeze --all 2>/dev/null | grep -v '^-e ' | sha256sum | cut -c1-16)  env_siren $("$BASE/env_siren/bin/pip" freeze --all 2>/dev/null | grep -v '^-e ' | sha256sum | cut -c1-16)"
} >"$ROOT/provenance_${SLURM_JOB_ID}_$TASK.txt"
cat "$ROOT/provenance_${SLURM_JOB_ID}_$TASK.txt"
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
  --gpu-memory-utilization 0.95 --max-num-seqs $((PARALLEL * CONCURRENCY)) \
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
{ grep -E 'KV cache|Maximum concurrency|dtype' "$VLOG" || true; } | cut -c1-220 | sort -u | head -n 6

set +u
source "$BASE/env_siren/bin/activate"
set -u
export PYTHONPATH="$CODE/src:$CODE/latent_risk/src:$CODE/latent_risk${PYTHONPATH:+:$PYTHONPATH}"
python -c "import prompt_siren, sys; print('code:', prompt_siren.__file__); sys.exit(not prompt_siren.__file__.startswith('$CODE'))"
python "$X/fir_screen_worker.py" chat --port "$PORT" --name "$NAME" \
  || { echo "the server failed on a real request; log: $VLOG" >&2; tail -n 40 "$VLOG" >&2; exit 4; }
EXTRA=(--max-steps "${MAX_STEPS:-100}")
[[ "$SMOKE" == 1 ]] && EXTRA+=(--smoke)
python "$X/fir_screen_worker.py" run --root "$ROOT" --name "$NAME" --port "$PORT" \
  --runs "${RUNS:-20}" --conditions "${CONDITIONS:-standard}" --task-index "$TASK" --task-count "$COUNT" \
  --parallel "$PARALLEL" --concurrency "$CONCURRENCY" --code "$CODE" --base "$BASE" \
  --work-dir "$NODE_TMP/apptainer" --log-dir "$BASE/logs/qwen-bf16" "${EXTRA[@]}"
[[ "$SMOKE" == 1 ]] && date >"$ROOT/.smoke_ok"
echo "[$(date)] finished"
