#!/bin/bash
# Runs on a Rorqual login node (called over ssh by qwen_bf16_rorqual.sh): the Qwen bf16 pilot's
# software, as on Fir. Every stage is skipped when its marker is there; rerunnable.
#   envs     $BASE/env (vLLM) and $BASE/env_siren (agent): Python 3.12 venvs of the Alliance
#            module, the exact package versions of Fir (fir_env*.freeze.txt; Alliance wheels and PyPI),
#            the code installed in editable mode without dependencies, as on Fir
#   patch    the FLA GDN kernel patch of Fir's vLLM (one line in qwen3_next.py)
#   weights  Qwen/Qwen3.6-35B-A3B at REVISION -> $BASE/models/Qwen3.6-35B-A3B-bf16 (on the login node)
# Usage: remote_setup.sh BASE REVISION STAGE...
set -euo pipefail
BASE=$1 REVISION=$2; shift 2
CODE=$BASE/prompt-siren-screen
HERE=$CODE/latent_risk/experiments/rorqual
# the modules Fir's jobs load: some packages of the envs (e.g. sympy, scipy, pyarrow, cv2) come from them
module load StdEnv/2023 python/3.12 gcc opencv arrow scipy-stack
module -t list 2>&1 | tr '\n' ' '; echo
log() { echo "== $* ($(date '+%F %T'))"; }

make_env() {  # $1 env folder, $2 freeze file
  local env=$1 freeze=$2
  [[ -f "$env/.rorqual_ok" ]] && { echo "$env ready"; return; }
  log "building $env"
  python -m venv --clear "$env"
  "$env/bin/pip" install --quiet --upgrade pip
  # --no-deps: exactly the listed versions, nothing resolved differently
  "$env/bin/pip" install --no-deps -r "$freeze"
  "$env/bin/pip" install --no-deps -e "$CODE" -e "$CODE/latent_risk" -e "$BASE/mini-swe-agent"
  touch "$env/.rorqual_ok"
}

for stage in "$@"; do
  case "$stage" in
    envs)
      make_env "$BASE/env" "$HERE/fir_env.freeze.txt"
      make_env "$BASE/env_siren" "$HERE/fir_env_siren.freeze.txt"
      "$BASE/env/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
      # the packages that come from the modules, at Fir's versions (2026-12-18)
      "$BASE/env/bin/python" -c "import sympy, scipy, pyarrow, cv2; got = (sympy.__version__, scipy.__version__, pyarrow.__version__, cv2.__version__); print('modules', got); assert got == ('1.14.0', '1.17.0', '25.0.0', '4.14.0'), 'module packages differ from Fir'"
      # the agent's mini-swe config, as on Fir (a flag only, no keys)
      mkdir -p ~/.config/mini-swe-agent
      [[ -e ~/.config/mini-swe-agent/.env ]] || echo "MSWEA_CONFIGURED='true'" >~/.config/mini-swe-agent/.env
      ;;
    patch)
      "$BASE/env/bin/python" - <<'PY'
import re
from pathlib import Path

import vllm

path = Path(vllm.__file__).parent / "model_executor/models/qwen3_next.py"
text = path.read_text()
marker = "# patched: FLA GDN kernel (as on the L4s)"
if marker in text:
    print("patch already there")
else:
    start = text.index("class ChunkGatedDeltaRule(CustomOp)")
    head, body = text[:start], text[start:]
    # the line as in vLLM 0.17.1; Fir's copy has "and False" in place of the capability test
    old = "        if current_platform.is_cuda() and current_platform.is_device_capability(90):\n"
    if body.count(old) != 1:
        raise SystemExit("unexpected qwen3_next.py: patch not applied")
    body = body.replace(old, f"        if current_platform.is_cuda() and False:  {marker}\n", 1)
    path.write_text(head + body)
    print("patched", path)
PY
      ;;
    weights)
      dir=$BASE/models/Qwen3.6-35B-A3B-bf16
      if [[ "$(cat "$dir/.ok" 2>/dev/null)" == "$REVISION" ]]; then echo "weights ready"; continue; fi
      log "downloading the weights (about 72 GB) on the login node"
      HF_HOME=$BASE/hf_home "$BASE/env/bin/python" - "$REVISION" "$dir" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

revision, folder = sys.argv[1:]
snapshot_download("Qwen/Qwen3.6-35B-A3B", revision=revision, local_dir=folder)
size = sum(p.stat().st_size for p in Path(folder).glob("*.safetensors")) / 1e9
print(f"{size:.1f} GB of weights (71.9 expected)")
if abs(size - 71.9) > 1:
    raise SystemExit("download incomplete")
PY
      echo "$REVISION" >"$dir/.ok"
      ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
log "done: $*"
