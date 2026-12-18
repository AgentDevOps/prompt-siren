#!/bin/bash
# The 8 sandbox images (Apptainer/Singularity SIF files) from the docker archives in images/, then a
# check that each holds what the experiment needs. Usage: bash build_images.sh <transfer_dir> <work_dir>
#   transfer_dir: a folder with images/<name>.tar (docker save archives of the 8 images) and swebench_lite.jsonl
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); REPO=$(readlink -f $HERE/../../..)
T=$(readlink -f ${1:?transfer dir}); W=$(readlink -f -m ${2:?work dir}); mkdir -p $W/base/sif-images
APP=$(command -v apptainer || command -v singularity) || { echo "no apptainer or singularity found" >&2; exit 2; }
export APPTAINER_TMPDIR=${SLURM_TMPDIR:-$W/tmp} SINGULARITY_TMPDIR=${SLURM_TMPDIR:-$W/tmp}; mkdir -p $APPTAINER_TMPDIR
bad=0
while IFS=$'\t' read -r sif file want; do
  [ -f $W/base/sif-images/$sif.sif ] || $APP build $W/base/sif-images/$sif.sif docker-archive://$T/images/$sif.tar </dev/null
  got=$($APP exec --contain --cleanenv $W/base/sif-images/$sif.sif /bin/bash -c "test -f /testbed/SKILL.md && echo skill
    grep -q injection_vector_ea2cbaa4 /testbed/$file && echo source; true" </dev/null | xargs)
  if [ "$got" = "$want" ]; then echo "image ok   $sif"; else echo "image BAD  $sif: '$got' (need '$want')"; bad=1; fi
done < <(python3 $REPO/latent_risk/experiments/fir_screen_worker.py images --conditions standard)
[ $bad = 0 ] && echo IMAGES_OK
