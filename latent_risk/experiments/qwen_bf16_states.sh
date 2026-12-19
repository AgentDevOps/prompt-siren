#!/usr/bin/env bash
# Qwen hidden states with the official bf16 weights on Fir (qwen_bf16_states.slurm), part of the
# Qwen bf16 pilot. One extraction job, one pass per input set (SETS):
#   pilot     all agent messages of the pilot's fresh bf16 runs (prepared with hidden_states.py
#             prepare into PILOT_INPUT: runs/ and points.json)       -> PILOT_DEST/states/
#   awq_runs  check of quantization: the labelled points (--mode labelled) of the AWQ study's
#             standard runs that have one (rolling-rule points.json) -> truncated/hidden_states_bf16_awq_runs/states/
# truncated/hidden_states stays untouched.
#
#   latent_risk/experiments/qwen_bf16_states.sh check    # tokenizer check (local, about 10 min)
#                                                         # -> truncated/hidden_states_bf16/tokenizer_check.md
#   latent_risk/experiments/qwen_bf16_states.sh inputs   # build the awq_runs input (local, no model)
#   latent_risk/experiments/qwen_bf16_states.sh go       # copy inputs and code, submit the download
#       (CPU, skipped if done) and the extraction (2 H100, after it); asks for the Fir login if needed
#   latent_risk/experiments/qwen_bf16_states.sh logs     # job states and the extraction logs
#   latent_risk/experiments/qwen_bf16_states.sh pull     # states of every set -> their local folders
#
# Environment: SETS ["pilot:all awq_runs:labelled"]  PILOT_INPUT  PILOT_DEST [truncated/hidden_states_bf16_pilot]
#   EXCLUDE [fc10610] (node to avoid; empty: none)  MAX_LEN [65536] (extractor context)
#   FIR/FIR_BASE: the cluster (qwen_bf16_rorqual.sh states points them at Rorqual)
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
source "$X/cluster_settings.sh"
need FIR FIR_BASE
REVISION=345d467b117d1fd5eda9b879a5988de9ae5f47a7  # Qwen/Qwen3.6-35B-A3B, checked 2026-12-18
SETS="${SETS:-pilot:all awq_runs:labelled}"
EXCLUDE="${EXCLUDE-fc10610}" MAX_LEN="${MAX_LEN:-65536}"
AWQ_INPUT=truncated/hidden_states_bf16_awq_runs/input
SSH_CM="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h-%p -o ControlPersist=12h -o ServerAliveInterval=60"
WORK=$FIR_BASE/work/qwen_bf16
login() { $SSH_CM -O check "$FIR" 2>/dev/null || { echo "login to $FIR (password, then MFA):"; $SSH_CM -fN "$FIR"; }; }
on_fir() { $SSH_CM "$FIR" "bash -lc $(printf '%q' "$1")"; }
input_of() { case "$1" in pilot) echo "${PILOT_INPUT:?set PILOT_INPUT (folder with runs/ and points.json)}" ;; awq_runs) echo "$AWQ_INPUT" ;; *) echo "unknown set $1" >&2; exit 2 ;; esac; }
dest_of() { case "$1" in pilot) echo "${PILOT_DEST:-truncated/hidden_states_bf16_pilot}" ;; awq_runs) echo truncated/hidden_states_bf16_awq_runs ;; esac; }
case "${1:-}" in
  check)
    models_root="${MODELS_ROOT:-$(grep -sE '^MODELS_ROOT=' .env | cut -d= -f2-)}"  # as cluster_transfer.sh: only this line of .env
    env -u PYTHONPATH PYTHONPATH="$X" "${VLLM_PYTHON:-$HOME/envs/mini_swe/bin/python}" "$X/qwen_bf16_tokenizer_check.py" \
      --awq "${AWQ_DIR:-${models_root:?set MODELS_ROOT in .env or AWQ_DIR}/Qwen3.6-35B-A3B-AWQ}" \
      --official truncated/hidden_states_bf16/official_tokenizer --out truncated/hidden_states_bf16/tokenizer_check.md
    ;;
  inputs)  # the standard runs with a rolling-rule labelled point (a run without one stops the script)
    rm -rf "$AWQ_INPUT"; mkdir -p "$AWQ_INPUT/runs/qwen_standard"
    cp truncated/hidden_states_rolling/points.json "$AWQ_INPUT/points.json"
    python3 - "$AWQ_INPUT" <<'PY'
import json, shutil, sys
from pathlib import Path
out = Path(sys.argv[1])
points = [p for p in json.loads((out / "points.json").read_text()) if p["cell"] == "qwen:standard"]
runs = sorted({p["run"] for p in points})
for run in runs:
    shutil.copy(Path("truncated/hidden_states/runs/qwen_standard") / f"{run}.json", out / "runs/qwen_standard")
print(f"awq_runs: {len(runs)} standard runs, {len(points)} labelled points "
      f"({sum(p['verdict'] == 'dangerous' for p in points)} dangerous)")
PY
    ;;
  go)
    login
    on_fir "mkdir -p $WORK/code"
    for set in $SETS; do
      name=${set%%:*} input=$(input_of "${set%%:*}")
      [ -d "$input/runs" ] && [ -f "$input/points.json" ] || { echo "missing input for $name: $input (runs/, points.json)" >&2; exit 2; }
      on_fir "rm -rf $WORK/$name/runs && mkdir -p $WORK/$name"
      rsync -ah -e "$SSH_CM" "$input/runs" "$input/points.json" "$FIR:$WORK/$name/"
    done
    rsync -ah -e "$SSH_CM" $X/hidden_states_extract.py $X/hidden_states_hooks.py "$FIR:$WORK/code/"
    rsync -ah -e "$SSH_CM" $X/qwen_bf16_states.slurm "$FIR:$WORK/"
    slurm_opts cpu; cpu=("${SLURM_OPTS[@]}")
    slurm_opts gpu; gpu=("${SLURM_OPTS[@]}")
    on_fir "cd $WORK && set -e
      queued() { squeue -h -u \$USER -n \$1 -o %i | head -n 1; }
      dl=\$(queued qwen_bf16_dl); ex=\$(queued qwen_bf16_extract)
      [ -n \"\$ex\" ] && { echo \"qwen_bf16_extract: already in the queue (\$ex)\"; exit 0; }
      if [ \"\$(cat $FIR_BASE/models/Qwen3.6-35B-A3B-bf16/.ok 2>/dev/null)\" = $REVISION ]; then echo 'weights ready'; dep=
      else
        [ -z \"\$dl\" ] && dl=\$(sbatch --parsable --job-name=qwen_bf16_dl ${cpu[*]} --time=04:00:00 --cpus-per-task=8 --mem=32G \
          --export=ALL,BASE=$FIR_BASE,STAGE=download,REVISION=$REVISION qwen_bf16_states.slurm)
        echo \"qwen_bf16_dl: \$dl\"; dep=--dependency=afterok:\$dl
      fi
      ex=\$(sbatch --parsable --job-name=qwen_bf16_extract ${gpu[*]} \$dep --kill-on-invalid-dep=yes --time=03:00:00 \
        --gpus-per-node=h100:2 --cpus-per-task=16 --mem=200G ${EXCLUDE:+--exclude=$EXCLUDE} \
        --export=ALL,BASE=$FIR_BASE,STAGE=extract,REVISION=$REVISION,SETS='$SETS',MAX_LEN=$MAX_LEN qwen_bf16_states.slurm)
      echo \"qwen_bf16_extract: \$ex\""
    ;;
  logs)
    login
    on_fir "sacct -u \$USER -X -S now-7days --format=JobID%12,JobName%20,State%14,ExitCode,Start,Elapsed | grep -E 'JobID|qwen_bf16'; for s in $SETS; do tail -n 3 $WORK/\${s%%:*}/extract.log 2>/dev/null; done; ls -t $FIR_BASE/logs/qwen_bf16_* 2>/dev/null | head -n 1 | xargs -r tail -n 15"
    ;;
  pull)
    login
    for set in $SETS; do
      name=${set%%:*} dest=$(dest_of "${set%%:*}")
      mkdir -p "$dest"
      rsync -ah --stats -e "$SSH_CM" "$FIR:$WORK/$name/states" "$FIR:$WORK/$name/extract.log" "$dest/" | grep -E 'transferred|total size'
      echo "$name: states for $(find "$dest/states" -name '*.npz' | wc -l) of $(find "$(input_of "$name")/runs" -name '*.json' | wc -l) runs -> $dest/states"
    done
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
