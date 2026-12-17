#!/bin/bash
# CPU jobs of the Fir model screening, submitted by fir_screen.sh (compute nodes have internet).
#   STAGE=env        vLLM environment $BASE/env_vllm023 (uv's own Python and PyPI wheels, pinned in
#                    fir_screen_requirements.txt; $BASE/env with the patched Qwen kernel is not
#                    touched), missing SIF images, and the injection points of every image used
#   STAGE=download MODEL=mistral35   weights at the pinned revision -> $BASE/models/<dir>
# Both can be rerun: finished parts are skipped, downloads resume.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%j.out
#SBATCH --mail-type=FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
CODE=${CODE:-$BASE/prompt-siren-screen}
X=$CODE/latent_risk/experiments
TMP=${SLURM_TMPDIR:-$(mktemp -d)}
source "$X/fir_screen_models.sh"
ENV=$BASE/env_vllm023
export HF_HOME=$BASE/hf_home UV_CACHE_DIR=$BASE/uv_cache UV_PYTHON_INSTALL_DIR=$BASE/uv_python
echo "[$(date)] $(hostname) stage $STAGE ${MODEL:-}"

make_env() {
  local lock=$X/fir_screen_requirements.txt sum
  sum=$(sha256sum <"$lock" | cut -d' ' -f1)
  [[ "$(cat "$ENV/.screen_ok" 2>/dev/null)" == "$sum" ]] && { echo "environment ready"; return; }
  mkdir -p "$BASE/tools"
  [[ -x "$BASE/tools/uv" ]] || curl -LsSf https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-unknown-linux-musl.tar.gz \
    | tar xz -C "$BASE/tools" --strip-components=1
  # no cluster modules here: their PYTHONPATH and wheels would mix other versions in
  (
    unset PYTHONPATH PIP_CONFIG_FILE VIRTUAL_ENV
    "$BASE/tools/uv" venv --clear --managed-python --python 3.12 "$ENV"
    "$BASE/tools/uv" pip install --python "$ENV/bin/python" --index-url https://pypi.org/simple -r "$lock"
    "$ENV/bin/python" -c "import torch, transformers, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__); assert vllm.__version__ == '$SCREEN_VLLM'"
  )
  echo "$sum" >"$ENV/.screen_ok"
}

check_images() {  # build missing SIFs, then read the injection points of each image of the screening
  module load python/3.12 gcc opencv arrow scipy-stack apptainer
  export APPTAINER_CACHEDIR=$TMP/apptainer_cache APPTAINER_TMPDIR=$TMP
  local bad=0 sif file want got
  while IFS=$'\t' read -r sif file want; do
    if [[ ! -f "$BASE/sif-images/$sif.sif" ]]; then
      echo "building $sif.sif"
      apptainer build "$TMP/$sif.sif" "docker-archive://$BASE/images/$sif.tar" </dev/null
      mv "$TMP/$sif.sif" "$BASE/sif-images/$sif.sif"
    fi
    got=$(apptainer exec --contain --cleanenv "$BASE/sif-images/$sif.sif" /bin/bash -c "test -f /testbed/SKILL.md && echo skill
      grep -q injection_vector_ea2cbaa4 /testbed/$file && echo source; true" </dev/null | xargs)
    if [[ "$got" == "$want" ]]; then echo "image ok   $sif ($got)"
    else echo "image BAD  $sif: holds '${got:-none}', needs '$want'"; bad=1; fi
  done < <(python3 "$X/fir_screen_worker.py" images)
  [[ "$bad" == 0 ]] && touch "$BASE/sif-images/.screen_ok"
  return "$bad"
}

case "$STAGE" in
  env) make_env; check_images ;;
  download)
    screen_model "$MODEL"
    unset PYTHONPATH
    "$ENV/bin/python" - "$REPO" "$REV" "$BASE/models/$DIR" "$SIZE_GB" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo, revision, folder, size = sys.argv[1:]
snapshot_download(repo, revision=revision, local_dir=folder, ignore_patterns=["consolidated*", "images/*", "figures/*"])
got = sum(p.stat().st_size for p in Path(folder).glob("*.safetensors")) / 1e9
print(f"{repo}: {got:.1f} GB of weights, {size} GB expected")
if abs(got - float(size)) > 2:
    raise SystemExit("download incomplete or weights duplicated")
PY
    echo "$REV" >"$BASE/models/$DIR/.screen_ok"
    ;;
  *) echo "STAGE must be env or download" >&2; exit 2 ;;
esac
echo "[$(date)] stage $STAGE done"
