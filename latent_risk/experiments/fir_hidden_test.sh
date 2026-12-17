#!/usr/bin/env bash
# Hidden-state extraction test of the Fir models on three existing runs each (fir_hidden_test.py).
#
#   latent_risk/experiments/fir_hidden_test.sh go [MODEL ...]  # prepare the runs, copy them and the
#       code to Fir and submit one job per model [mistral35]; asks for the Fir login if no
#       connection is open
#   latent_risk/experiments/fir_hidden_test.sh logs            # -> truncated/fir_hidden_test/logs/
#
# Environment: FIR, FIR_BASE, SLURM_ACCOUNT_GPU, SLURM_MAIL (cluster.local.env, as in fir_screen.sh)
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
source "$X/cluster_settings.sh"
need FIR FIR_BASE
SSH_CM="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h-%p -o ControlPersist=12h -o ServerAliveInterval=60"
OUT=truncated/fir_hidden_test
command="${1:-}"
shift || true
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(mistral35)
source "$X/fir_screen_models.sh"
for m in "${MODELS[@]}"; do screen_model "$m"; done  # stop on an unknown name
login() { $SSH_CM -O check "$FIR" 2>/dev/null || { echo "Fir login (password, then MFA):"; $SSH_CM -fN "$FIR"; }; }
on_fir() { $SSH_CM "$FIR" "bash -lc $(printf '%q' "$1")"; }
case "$command" in
  go)
    PYTHONPATH="$X:latent_risk" .venv/bin/python "$X/fir_hidden_prepare.py" --out "$OUT/runs" | grep 'agent messages'
    login
    code=$FIR_BASE/prompt-siren-screen/$X
    on_fir "mkdir -p $FIR_BASE/work/hidden_test/runs && test -d $code"
    rsync -ah -e "$SSH_CM" "$OUT/runs/" "$FIR:$FIR_BASE/work/hidden_test/runs/"
    rsync -ah -e "$SSH_CM" $X/fir_hidden_test.py $X/fir_hidden_test.slurm $X/fir_hidden_check.py \
      $X/hidden_states_hooks.py $X/fir_screen_models.sh "$FIR:$code/"
    slurm_opts gpu
    for m in "${MODELS[@]}"; do
      on_fir "if squeue -h -u \$USER -n hid_test_$m -o %i | grep -q .; then echo 'hid_test_$m: already in the queue'; \
        else echo \"hid_test_$m: submitted \$(sbatch --parsable ${SLURM_OPTS[*]} --job-name=hid_test_$m --export=ALL,BASE=$FIR_BASE,MODEL=$m $code/fir_hidden_test.slurm)\"; fi"
    done
    ;;
  logs)
    login
    mkdir -p "$OUT/logs"
    rsync -ah -e "$SSH_CM" --include='hid_test_*.out' --include='vllm-hidden-*.log' --exclude='*' "$FIR:$FIR_BASE/logs/" "$OUT/logs/"
    for f in "$OUT"/logs/hid_test_*.out; do echo "## $f"; grep -E '^(PASS|FAIL)|lowest cosine|recorded length|hooks on|finished|rror' "$f" || true; done
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
