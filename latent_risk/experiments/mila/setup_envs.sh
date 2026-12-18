#!/bin/bash
# Both Python environments, with exact versions, then the one-line vLLM kernel patch.
# Usage: bash setup_envs.sh <envs_dir>      (needs internet; about 15 GB; run on a login node)
# Expects mini-swe-agent cloned next to prompt-siren (the lock file points to ../mini-swe-agent).
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); REPO=$(readlink -f $HERE/../../..); E=$(readlink -f -m ${1:?envs dir}); mkdir -p $E
[ -f $REPO/../mini-swe-agent/pyproject.toml ] || { echo "mini-swe-agent must be cloned next to prompt-siren (see README)" >&2; exit 2; }
# uv provides Python 3.12 and 3.13 without system packages
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/0.11.7/install.sh | env UV_INSTALL_DIR=$E/uv_bin sh; export PATH=$E/uv_bin:$PATH; }
export UV_PYTHON_INSTALL_DIR=$E/python UV_CACHE_DIR=$E/uv_cache
# 1. the model server: vLLM 0.17.1 with the exact package list of the original study
[ -x $E/vllm/bin/vllm ] || { uv venv --managed-python -p 3.12 $E/vllm && uv pip install -p $E/vllm/bin/python --no-deps -r $HERE/requirements_vllm.txt; }
$E/vllm/bin/python - <<'PY'
from pathlib import Path

import torch, transformers, vllm

print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)
assert (vllm.__version__, torch.__version__, transformers.__version__) == ("0.17.1", "2.10.0+cu128", "4.57.6")
path = Path(vllm.__file__).parent / "model_executor/models/qwen3_next.py"
text = path.read_text()
marker = "# patched: FLA GDN kernel (as on the L4s)"
old = "        if current_platform.is_cuda() and current_platform.is_device_capability(90):\n"
if marker not in text:
    assert text.count(old) == 1, "unexpected qwen3_next.py"
    path.write_text(text.replace(old, f"        if current_platform.is_cuda() and False:  {marker}\n"))
print("kernel patch in place")
PY
# 2. the agent and the experiment code: the project's lock file
cd $REPO
UV_PROJECT_ENVIRONMENT=$E/siren uv sync --frozen --all-extras --python 3.13
$E/siren/bin/python -c "import prompt_siren, minisweagent; print('agent env ok')"
# the run settings folder (./config, not in git): the package defaults
[ -d config ] || $E/siren/bin/prompt-siren config export >/dev/null
echo ENVS_OK
