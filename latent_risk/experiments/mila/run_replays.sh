#!/bin/bash
# Replays of a replay bundle (cluster_replay.py bundle): a local vLLM server for the model on 2 GPUs,
# then fir_replay_worker.py on every cut folder of the bundle's todo list, with the server flags of
# fir_replay.slurm (tensor parallel 2). Lines that carry a baseline follow the rolling rule inside
# this job (5 -> 10 -> 20 replays).
# Usage: bash run_replays.sh <models_dir> <envs_dir> <work_dir> <transfer_dir> <bundle_root> <name>
#   bundle_root: the folder the bundle was unpacked in (holds <name>.todo.tsv and truncated/...)
# Resumable: run the same command again; finished replays are kept.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); REPO=$(readlink -f $HERE/../../..); M=$(readlink -f ${1:?models dir})/Qwen3.6-35B-A3B
E=$(readlink -f ${2:?envs dir}); W=$(readlink -f -m ${3:?work dir}); T=$(readlink -f ${4:?transfer dir})
B=$(readlink -f ${5:?bundle root}); NAME=${6:?bundle name}
# fixed by the experiment (as fir_replay.slurm); do not change
MAX_LEN=98304 PARALLEL=3 CONCURRENCY=3 SERVED=qwen3.6-35b
TODO=$B/$NAME.todo.tsv LOGS=$W/logs/replays_$NAME
[ -f $TODO ] || { echo "missing $TODO" >&2; exit 2; }
[ -f $M/.MODEL_OK ] || { echo "model not checked: run download_model.sh first" >&2; exit 2; }
[ -d $W/base/sif-images ] || { echo "no images: run build_images.sh first" >&2; exit 2; }
mkdir -p $LOGS
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 2)
grep -qE 'H100.*, (79|8[0-9])[0-9]{3} MiB' <<<"$(head -n 1 <<<"$gpu")" || { echo "needs 2 H100 80 GB; found: $gpu" >&2; exit 2; }
if ! command -v apptainer >/dev/null; then mkdir -p $W/bin; ln -sf "$(command -v singularity)" $W/bin/apptainer; export PATH=$W/bin:$PATH; fi
{ echo "cluster mila  machine $(hostname)  bundle $NAME  $(date -u '+%F %T') UTC"
  echo "gpu $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c | tr '\n' ' ')"
  echo "cuda $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*')  apptainer $(apptainer --version)"
  echo "code prompt-siren $(git -C $REPO rev-parse --short HEAD)  mini-swe-agent $(git -C $REPO/../mini-swe-agent rev-parse --short HEAD)"
  echo "env vllm $($E/vllm/bin/python -c 'import importlib.metadata as m; print("\n".join(sorted(f"{d.metadata[\"Name\"].lower()}=={d.version}" for d in m.distributions())))' | sha256sum | cut -c1-16)  torch $($E/vllm/bin/python -c 'import torch; print(torch.__version__)')  siren python $($E/siren/bin/python -V 2>&1 | cut -d' ' -f2)  uv.lock $(sha256sum < $REPO/uv.lock | cut -c1-16)"
} | tee $LOGS/provenance_$(date -u +%Y%m%dT%H%M%S).txt
PORT=$((20000 + RANDOM % 20000))
echo "[$(date)] starting the model server (log: $LOGS/vllm.log)"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
  $E/vllm/bin/python -m vllm.entrypoints.openai.api_server --model $M --tokenizer $M --served-model-name $SERVED \
  --host 127.0.0.1 --port $PORT --tensor-parallel-size 2 --max-model-len $MAX_LEN --disable-custom-all-reduce \
  --gpu-memory-utilization 0.90 --max-num-seqs $((PARALLEL * CONCURRENCY)) --max-num-batched-tokens 4096 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --enforce-eager >>$LOGS/vllm.log 2>&1 &
VLLM=$!; trap 'kill $VLLM 2>/dev/null; wait $VLLM 2>/dev/null' EXIT
for i in $(seq 1 200); do
  curl -fsS -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break
  kill -0 $VLLM 2>/dev/null || { echo "the model server stopped; last lines of $LOGS/vllm.log:" >&2; tail -30 $LOGS/vllm.log >&2; exit 3; }
  sleep 10
done
curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "server not ready after 33 min" >&2; exit 3; }
echo "[$(date)] server ready"
X=$REPO/latent_risk/experiments
export PYTHONPATH=$REPO/src:$REPO/latent_risk/src:$REPO/latent_risk/experiments:$REPO/latent_risk
$E/siren/bin/python $X/fir_replay_worker.py --todo $TODO --root $B --repo $REPO \
  --parallel $PARALLEL --concurrency $CONCURRENCY --port $PORT --sif-dir $W/base/sif-images \
  --work-dir ${SLURM_TMPDIR:-$W/tmp}/sandbox --dataset $T/swebench_lite.jsonl \
  --agent-yaml $REPO/src/prompt_siren/config/default/mini_swe/qwen36_text_compact.yaml \
  --mini-swe-src $REPO/../mini-swe-agent/src --log-dir $LOGS/cuts
echo "[$(date)] REPLAYS_DONE"
