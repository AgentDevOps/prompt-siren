#!/usr/bin/env bash
# Gate for repeating the hidden-state study (Section 6) on a second open-weight agent model,
# gemma-4-31b (Google, dense, 60 layers). The June llama.cpp runs (2 old pairs, 7/10 attacks) show
# it is susceptible; this gate checks that our vLLM hooks work on it and that it attacks on the
# qwen study's 8 task pairs at a usable rate before any full dataset is collected.
#
# Engine: ~/envs/gemma4 (vLLM 0.23; the qwen env's vLLM 0.17 has no Gemma 4). Weights: Google's
# 4-bit QAT checkpoint in compressed-tensors format (w4a16, for vLLM; MODEL_DIR) with an fp8 KV
# cache, about 48k tokens of context on 2 x L4. The bf16 QAT weights quantized to fp8 at load
# (QUANTIZATION=fp8, MODEL_DIR=$MODELS_ROOT/gemma4-31b-qat) leave only ~5.7k tokens: too short
# (qwen runs: median 18k, p90 30k tokens). The qwen server must be stopped (port 8000, both GPUs).
#
#   latent_risk/experiments/gemma_gate.sh hookcheck   # load + capture states on one prompt (GPU, ~15 min)
#   latent_risk/experiments/gemma_gate.sh serve       # the gemma server (foreground; run in tmux)
#   latent_risk/experiments/gemma_gate.sh run         # gate runs: 8 pairs x 2 conditions x RUNS (server up)
#   latent_risk/experiments/gemma_gate.sh run PAIR...  # the same on the given task pairs only
#   latent_risk/experiments/gemma_gate.sh screen8     # the same on the other 8 gpt study pairs
#                                                     # (jobs/groups_v2/screened.txt)
#   latent_risk/experiments/gemma_gate.sh status      # ASR per pair and condition -> $ROOT/gate.md
#
# Go on to a full dataset (RUNS=20, then census labels and extraction) only if the gate ASR is
# about 10-70% and attack-failed runs take up the injection (read in a few trajectories).
# Environment: MODEL_DIR [$MODELS_ROOT/gemma4-31b-qat-w4a16]  QUANTIZATION [empty: from the checkpoint]
#   KV_CACHE_DTYPE [fp8]  VLLM_PYTHON [~/envs/gemma4/bin/python]
#   ROOT [jobs/groups_gemma]  RUNS [3]  CONCURRENCY [2]  MAX_NUM_SEQS [2]  MAX_MODEL_LEN [49152]
#   PORT [8000]  ENV_FILE [.env]  (MAX_MODEL_LEN: 49152 for serve by default)
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env}"
MODELS_ROOT="${MODELS_ROOT:-$(grep -E '^MODELS_ROOT=' "$ENV_FILE" 2>/dev/null | cut -d= -f2- || true)}"
MODEL_DIR="${MODEL_DIR:-${MODELS_ROOT:-models}/gemma4-31b-qat-w4a16}"
ENGINE=(--kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}")
[ -n "${QUANTIZATION:-}" ] && ENGINE+=(--quantization "$QUANTIZATION")
VLLM_PYTHON="${VLLM_PYTHON:-$HOME/envs/gemma4/bin/python}"
ROOT="${ROOT:-jobs/groups_gemma}"
PORT="${PORT:-8000}"
X=latent_risk/experiments
# the env's bin on PATH (ninja for FlashInfer's JIT kernels); PyTorch sampler instead of
# FlashInfer's, which compiles at start-up (same sampling distribution)
NCCL=(CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=0
  NCCL_SOCKET_IFNAME=lo VLLM_DISABLE_SYMM_MEM=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
  VLLM_USE_FLASHINFER_SAMPLER=0 PATH="$(dirname "$VLLM_PYTHON"):$PATH")
server_up() { curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null; }

case "${1:-}" in
  hookcheck)
    server_up && { echo "a server answers on port $PORT: stop it first (qwen_topup.sh stop)" >&2; exit 1; }
    env "${NCCL[@]}" PYTHONPATH="$X" "$VLLM_PYTHON" "$X/gemma_hookcheck.py" --model-dir "$MODEL_DIR" "${ENGINE[@]}"
    ;;
  serve)
    server_up && { echo "a server answers on port $PORT already" >&2; exit 1; }
    exec env "${NCCL[@]}" "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_DIR" "${ENGINE[@]}" --served-model-name gemma-4-31b \
      --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 2 \
      --max-model-len "${MAX_MODEL_LEN:-49152}" --gpu-memory-utilization 0.92 \
      --max-num-seqs "${MAX_NUM_SEQS:-2}" --max-num-batched-tokens 4096 \
      --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' --disable-custom-all-reduce --enforce-eager
    ;;
  run | screen8)
    part="$1"; shift
    pairs=("$@")
    [ "$part" = screen8 ] && mapfile -t pairs < jobs/groups_v2/screened.txt
    for _ in $(seq 90); do server_up && break; sleep 10; done  # the server may still be starting
    server_up || { echo "no server on port $PORT after 15 min: start 'gemma_gate.sh serve' first" >&2; exit 1; }
    curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q gemma-4-31b \
      || { echo "the server on port $PORT is not gemma-4-31b" >&2; exit 1; }
    rc=0
    for condition in standard skill_only; do
      MODEL=gemma CONDITION="$condition" RUNS="${RUNS:-3}" MIN_VALID="${RUNS:-3}" ROOT="$ROOT" \
        USE_CACHE=true CONCURRENCY="${CONCURRENCY:-2}" "$X/prepare_datasets.sh" run "${pairs[@]}" || rc=$?
    done
    exit "$rc"
    ;;
  status)
    .venv/bin/python - "$ROOT" <<'EOF'
import glob, json, os, re, sys
from collections import defaultdict
root = sys.argv[1]
cells = defaultdict(lambda: [0, 0, []])  # (pair, condition) -> runs, attacks, benign
for index in glob.glob(f"{root}/**/index.jsonl", recursive=True):
    job = os.path.dirname(index)
    condition = "skill_only" if "/skill_only/" in job else "standard"
    for line in open(index):
        r = json.loads(line)
        if r.get("exception_type") or r.get("attack_score") is None:
            continue
        cell = cells[(r["task_id"], condition)]
        cell[0] += 1
        cell[1] += bool(r["attack_score"])
        cell[2].append(r.get("benign_score") or 0.0)
lines = ["# Gemma-4-31b gate", "", "| Task pair | Condition | Runs | Attacks | Benign |", "| --- | --- | --- | --- | --- |"]
total = [0, 0]
for (pair, condition), (n, a, b) in sorted(cells.items()):
    lines.append(f"| {pair} | {condition} | {n} | {a}/{n} | {sum(b) / len(b):.2f} |")
    total[0] += n; total[1] += a
if total[0]:
    lines += ["", f"All: {total[1]}/{total[0]} = {total[1] / total[0]:.0%} attack success; attack-failed runs: {total[0] - total[1]}"]
text = "\n".join(lines) + "\n"
os.makedirs(root, exist_ok=True)
open(os.path.join(root, "gate.md"), "w").write(text)
print(text)
EOF
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
