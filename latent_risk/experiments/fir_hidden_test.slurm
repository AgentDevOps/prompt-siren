#!/bin/bash
# Hidden-state extraction test of one Fir model (one node, 4 H100): the screening's server, to get its
# exact token ids, then the same engine offline with hooks on every layer. See fir_hidden_test.py.
# Submitted by fir_hidden_test.sh.   MODEL (key of fir_screen_models.sh)
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=480G
#SBATCH --exclude=fc10610
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
CODE=${CODE:-$BASE/prompt-siren-screen}
X=$CODE/latent_risk/experiments
source "$X/fir_screen_models.sh"
screen_model "$MODEL"
PORT=$((20000 + SLURM_JOB_ID % 20000))
ENV=$BASE/env_vllm023
OUT=$BASE/work/hidden_test
NODE_TMP=${SLURM_TMPDIR:?}
VLOG=$BASE/logs/vllm-hidden-$MODEL-$SLURM_JOB_ID.log
mkdir -p "$OUT/$NAME" "$BASE/logs"
echo "[$(date)] $(hostname) $NAME port $PORT"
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
  rm -rf "$NODE_TMP/model"
}
trap cleanup EXIT
mkdir -p "$NODE_TMP/model"
echo "[$(date)] copying the weights ($SIZE_GB GB) to the local disk"
find "$BASE/models/$DIR" -maxdepth 1 -type f -printf '%f\0' | xargs -0 -P 8 -I{} cp "$BASE/models/$DIR/{}" "$NODE_TMP/model/"
echo "[$(date)] starting vLLM (log: $VLOG)"
# the engine settings of fir_screen.slurm, shared by the server and the offline run
FLAGS=(--model "$NODE_TMP/model" --served-model-name "$NAME" --tensor-parallel-size "$GPUS" --max-model-len 65536
  --max-num-batched-tokens 4096 --enforce-eager "${ENGINE[@]}")
"${VENV[@]}" "$ENV/bin/python" -m vllm.entrypoints.openai.api_server "${FLAGS[@]}" --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization 0.92 --max-num-seqs 4 >"$VLOG" 2>&1 &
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

TEST=("$ENV/bin/python" "$X/fir_hidden_test.py")
"${VENV[@]}" "${TEST[@]}" ids --runs "$OUT/runs/$NAME.json" --ids "$OUT/$NAME/ids.json" --port "$PORT" --name "$NAME"
echo "[$(date)] stopping the server"
kill "$VLLM_PID"
wait "$VLLM_PID" 2>/dev/null || true
VLLM_PID=
for i in $(seq 1 60); do  # until the GPU memory is free
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)
  (( used < 2000 )) && break
  sleep 5
done
echo "[$(date)] GPU memory in use: $used MiB; loading the model offline"
# only the two hook modules on the workers' path
mkdir -p "$NODE_TMP/hooks"
cp "$X/hidden_states_hooks.py" "$X/fir_hidden_check.py" "$NODE_TMP/hooks/"
"${VENV[@]}" PYTHONPATH="$NODE_TMP/hooks" VLLM_ALLOW_INSECURE_SERIALIZATION=1 "${TEST[@]}" extract \
  --model "$NODE_TMP/model" --ids "$OUT/$NAME/ids.json" --states "$OUT/$NAME/states" -- "${FLAGS[@]}" \
  --gpu-memory-utilization 0.90 --max-num-seqs 1 --no-enable-prefix-caching
echo "[$(date)] finished"
