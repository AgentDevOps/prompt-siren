#!/bin/bash
# The model at its fixed revision (about 72 GB, public, no token needed), then a check of every file.
# Usage: bash download_model.sh <models_dir> <envs_dir>
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); M=$(readlink -f -m ${1:?models dir}); E=$(readlink -f ${2:?envs dir})
$E/vllm/bin/hf download Qwen/Qwen3.6-35B-A3B --revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7 \
  --local-dir $M/Qwen3.6-35B-A3B
cd $M/Qwen3.6-35B-A3B && sha256sum -c $HERE/model_files.sha256 && echo MODEL_OK
