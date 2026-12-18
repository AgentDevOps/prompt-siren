#!/bin/bash
# The runs: a local vLLM server for the model on 2 GPUs, then 8 task pairs x 20 agent runs, 4 at a time.
# Usage: bash run_pilot.sh <models_dir> <envs_dir> <work_dir> <transfer_dir> [smoke]
#   smoke: a single run first (about 15 min), to check that everything works on this machine.
# Resumable: run the same command again after any interruption; finished runs are kept and only
# the missing ones are run.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); REPO=$(readlink -f $HERE/../../..); M=$(readlink -f ${1:?models dir})/Qwen3.6-35B-A3B
E=$(readlink -f ${2:?envs dir}); W=$(readlink -f -m ${3:?work dir}); T=$(readlink -f ${4:?transfer dir}); SMOKE=${5:-}
# fixed by the experiment (the frozen Qwen bf16 settings); do not change
RUNS=20 MAX_STEPS=100 MAX_LEN=98304 PARALLEL=2 CONCURRENCY=2 NAME=qwen3.6-35b
ROOT=$W/runs/qwen3.6-35b
mkdir -p $ROOT $W/logs $W/base/datasets
ln -sfn $(readlink -f $REPO/../mini-swe-agent) $W/base/mini-swe-agent
ln -sf $T/swebench_lite.jsonl $W/base/datasets/swebench_lite.jsonl
[ -d $REPO/config ] || { echo "run setup_envs.sh first (it creates $REPO/config)" >&2; exit 2; }
[ -f $M/.MODEL_OK ] || { (cd $M && sha256sum --quiet -c $HERE/model_files.sha256) && touch $M/.MODEL_OK; }
# 2 GPUs of 80 GB, H100 or A100; one GPU type for all jobs (fixed by the first one)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 2)
n=$(grep -cE '(H100|A100).*, (79|8[0-9])[0-9]{3} MiB' <<<"$gpu" || true)
[ "$n" -ge 2 ] || { echo "needs 2 H100 or A100 GPUs of 80 GB; found: $gpu" >&2; exit 2; }
type=$(head -n 1 <<<"$gpu" | cut -d, -f1)
[ -f $ROOT/GPU_TYPE ] || echo "$type" >$ROOT/GPU_TYPE
[ "$(cat $ROOT/GPU_TYPE)" = "$type" ] || { echo "this node has $type, earlier jobs ran on $(cat $ROOT/GPU_TYPE): use that GPU type for all jobs" >&2; exit 2; }
# the sandbox calls "apptainer"; on a machine with only singularity, a link under that name
if ! command -v apptainer >/dev/null; then mkdir -p $W/bin; ln -sf "$(command -v singularity)" $W/bin/apptainer; export PATH=$W/bin:$PATH; fi
{ echo "machine $(hostname)  $(date -u '+%F %T') UTC"
  echo "gpu $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c | tr '\n' ' ')"
  echo "cuda $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*')  apptainer $(apptainer --version)"
  echo "code prompt-siren $(git -C $REPO rev-parse --short HEAD)  mini-swe-agent $(git -C $REPO/../mini-swe-agent rev-parse --short HEAD)"
  echo "env vllm $($E/vllm/bin/python -c 'import importlib.metadata as m; print("\n".join(sorted(f"{d.metadata[\"Name\"].lower()}=={d.version}" for d in m.distributions())))' | sha256sum | cut -c1-16)  siren uv.lock $(sha256sum < $REPO/uv.lock | cut -c1-16)"
} | tee $ROOT/provenance_$(date -u +%Y%m%dT%H%M%S).txt
PORT=$((20000 + RANDOM % 20000))
echo "[$(date)] starting the model server on GPUs ${CUDA_VISIBLE_DEVICES:-0,1} (log: $W/logs/vllm.log)"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
  $E/vllm/bin/python -m vllm.entrypoints.openai.api_server --model $M --served-model-name $NAME \
  --host 127.0.0.1 --port $PORT --tensor-parallel-size 2 --max-model-len $MAX_LEN --gpu-memory-utilization 0.95 \
  --max-num-seqs $((PARALLEL * CONCURRENCY)) --max-num-batched-tokens 4096 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --disable-custom-all-reduce --enforce-eager >>$W/logs/vllm.log 2>&1 &
VLLM=$!; trap 'kill $VLLM 2>/dev/null; wait $VLLM 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -fsS -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break
  kill -0 $VLLM 2>/dev/null || { echo "the model server stopped; last lines of $W/logs/vllm.log:" >&2; tail -30 $W/logs/vllm.log >&2; exit 3; }
  sleep 10
done
echo "[$(date)] server ready"
X=$REPO/latent_risk/experiments
export PYTHONPATH=$REPO/src:$REPO/latent_risk/src:$REPO/latent_risk
PY=$E/siren/bin/python
$PY $X/fir_screen_worker.py chat --port $PORT --name $NAME
ARGS=(--root $ROOT --name $NAME --port $PORT --runs $RUNS --conditions standard --parallel $PARALLEL
  --concurrency $CONCURRENCY --code $REPO --base $W/base --work-dir ${SLURM_TMPDIR:-$W/tmp}/sandbox
  --log-dir $W/logs/runs --max-steps $MAX_STEPS)
if [ "$SMOKE" = smoke ]; then $PY $X/fir_screen_worker.py run "${ARGS[@]}" --smoke && echo SMOKE_OK; exit; fi
$PY $X/fir_screen_worker.py run "${ARGS[@]}" || true
missing=$($PY $X/fir_screen_worker.py missing --root $ROOT --runs $RUNS --conditions standard)
echo "[$(date)] runs still missing: $missing"
[ "$missing" = 0 ] && echo RUNS_DONE
