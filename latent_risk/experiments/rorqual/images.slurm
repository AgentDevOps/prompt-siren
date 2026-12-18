#!/bin/bash
# Rorqual: SIF images of the Qwen bf16 pilot from the docker archives in $BASE/images, then the
# injection points of each image (as fir_screen_setup.slurm on Fir). Submitted by qwen_bf16_rorqual.sh.
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%j.out
#SBATCH --mail-type=FAIL
set -euo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
X=$BASE/prompt-siren-screen/latent_risk/experiments
TMP=${SLURM_TMPDIR:-$(mktemp -d)}
module load apptainer
export APPTAINER_CACHEDIR=$TMP/apptainer_cache APPTAINER_TMPDIR=$TMP
mkdir -p "$BASE/sif-images"
bad=0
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
done < <(python3 "$X/fir_screen_worker.py" images --conditions standard)
exit "$bad"
