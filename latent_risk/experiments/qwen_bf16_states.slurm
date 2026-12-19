#!/bin/bash
# Qwen hidden states with the official bf16 weights (Qwen bf16 pilot). Submitted by
# qwen_bf16_states.sh:
#   STAGE=download (CPU)  official weights at REVISION -> $BASE/models/Qwen3.6-35B-A3B-bf16
#   STAGE=extract  (2 H100) hidden_states_extract.py, unchanged, once per input set, in $BASE/env
#                  (the vLLM of the Qwen replays, with the patched FLA GDN kernel), bfloat16 as the
#                  model comes. SETS="name:mode ...": each set is $BASE/work/qwen_bf16/<name>/ with
#                  runs/ and points.json (copied from astra3); its states go to states/ there.
#                  MAX_LEN [65536]: the extractor's context (the bf16 runs reach 98,304).
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
REPO=Qwen/Qwen3.6-35B-A3B
REVISION=${REVISION:?}
MODEL_DIR=$BASE/models/Qwen3.6-35B-A3B-bf16
WORK=$BASE/work/qwen_bf16
echo "[$(date)] $(hostname) stage $STAGE revision $REVISION"
case "$STAGE" in
  download)
    [[ "$(cat "$MODEL_DIR/.ok" 2>/dev/null)" == "$REVISION" ]] && { echo "weights ready"; exit 0; }
    env -u PYTHONPATH HF_HOME="$BASE/hf_home" "$BASE/env_vllm023/bin/python" - "$REPO" "$REVISION" "$MODEL_DIR" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo, revision, folder = sys.argv[1:]
snapshot_download(repo, revision=revision, local_dir=folder)
size = sum(p.stat().st_size for p in Path(folder).glob("*.safetensors")) / 1e9
print(f"{repo}@{revision}: {size:.1f} GB of weights (71.9 expected)")
if abs(size - 71.9) > 1:
    raise SystemExit("download incomplete")
PY
    echo "$REVISION" >"$MODEL_DIR/.ok"
    ;;
  extract)
    [[ "$(cat "$MODEL_DIR/.ok" 2>/dev/null)" == "$REVISION" ]] || { echo "weights missing: $MODEL_DIR" >&2; exit 2; }
    SETS=${SETS:?set SETS, e.g. "pilot:all awq_runs:labelled"}
    for path in "$WORK/code/hidden_states_extract.py" "$WORK/code/hidden_states_hooks.py"; do
      [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 2; }
    done
    for set in $SETS; do
      [[ -d "$WORK/${set%%:*}/runs" && -f "$WORK/${set%%:*}/points.json" ]] || { echo "missing input: $WORK/${set%%:*}" >&2; exit 2; }
    done
    QWEN3_NEXT=$BASE/env/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_next.py
    grep -q "patched: FLA GDN kernel" "$QWEN3_NEXT" || { echo "vLLM not patched: $QWEN3_NEXT" >&2; exit 2; }
    module load python/3.12 gcc opencv arrow scipy-stack
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    NODE_TMP=${SLURM_TMPDIR:?}
    trap 'rm -rf "$NODE_TMP/model"' EXIT
    echo "[$(date)] copying the weights to the local disk"
    rsync -a --exclude='.cache' "$MODEL_DIR/" "$NODE_TMP/model/"
    echo "[$(date)] copied ($(du -sh "$NODE_TMP/model" | cut -f1))"
    # the script's folder holds only the two modules it needs (the workers import the hooks by name)
    cd "$WORK/code"
    failed=0
    for set in $SETS; do
      name=${set%%:*} mode=${set#*:}
      echo "[$(date)] set $name, mode $mode"
      PYTHONPATH="$WORK/code:${PYTHONPATH:-}" VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_HOST_IP=127.0.0.1 \
        NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
        "$BASE/env/bin/python" hidden_states_extract.py --model-dir "$NODE_TMP/model" --out "$WORK/$name" \
        --mode "$mode" --max-model-len "${MAX_LEN:-65536}" 2>&1 | tee -a "$WORK/$name/extract.log"
      total=$(find "$WORK/$name/runs" -name '*.json' | wc -l)
      done=$(find "$WORK/$name/states" -name '*.npz' 2>/dev/null | wc -l)
      echo "[$(date)] set $name: states for $done of $total runs"
      (( done == total )) || failed=1
    done
    exit "$failed"
    ;;
  *) echo "STAGE must be download or extract" >&2; exit 2 ;;
esac
echo "[$(date)] stage $STAGE done"
