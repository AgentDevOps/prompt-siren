#!/usr/bin/env bash
# Screening of larger open-weight agent models on Fir (rq3/fir_model_screen_brief.md): fresh attack
# runs of the 8 qwen task pairs with the qwen agent settings and only the model swapped.
#
# On astra3:
#   latent_risk/experiments/fir_screen.sh go [MODEL ...]   # everything, in the tmux session fir-screen
#       [mistral35 minimax27]: asks for the Fir password and MFA once (not at all if a connection is
#       still open), copies the code and any missing image, and submits on Fir, per model:
#         environment + image check (CPU) -> download (CPU) -> smoke test, 1 run -> screening array
#       each job starts only if the one before it succeeded. Safe to rerun: finished steps and jobs
#       still in the queue are skipped, and the screening only tops up missing runs.
#   latent_risk/experiments/fir_screen.sh jobs             # state of the screening jobs on Fir
#   latent_risk/experiments/fir_screen.sh logs             # job states and logs -> truncated/fir_screen_logs/
#   latent_risk/experiments/fir_screen.sh pull             # runs -> jobs/groups_openweight/<served name>/
#   latent_risk/experiments/fir_screen.sh status [MODEL ...]  # attack success, format errors, uptake
# Full gate for a promising model (8 pairs x 2 conditions x 3 runs; tops up the quick pass):
#   RUNS=3 CONDITIONS=standard:skill_only TASKS=4 latent_risk/experiments/fir_screen.sh go mistral35
# The same with 100 agent steps instead of 50 (the settings' step_limit 100 counts two per step); own
# folder groups_openweight_steps100, so nothing is mixed. Give MAX_STEPS to `status` as well:
#   MAX_STEPS=100 RUNS=3 CONDITIONS=standard:skill_only TASKS=4 latent_risk/experiments/fir_screen.sh go mistral35
# Collection of 20 runs per cell, one cell per array task (4 runs at a time), 96k context:
#   MAX_STEPS=100 MAX_LEN=98304 RUNS=20 CONDITIONS=standard:skill_only TASKS=16 PARALLEL=1 CONCURRENCY=4 \
#     latent_risk/experiments/fir_screen.sh go mistral35
#
# Environment: RUNS [2]  CONDITIONS [standard]  TASKS [2] (array tasks)  MAX_STEPS [0]
#   PARALLEL [2] (cells at a time)  CONCURRENCY [2] (runs per cell at a time)  MAX_LEN [65536]  DRY [0] (print the sbatch
#   commands)  FIR  FIR_BASE  SLURM_ACCOUNT_GPU  SLURM_ACCOUNT_CPU  SLURM_MAIL (cluster.local.env, see cluster.example.env)
# `submit` and `missing-images` are the Fir side, called over ssh by `go`. The code goes to its own
# folder (prompt-siren-screen), so the queued replay jobs keep the copy they were submitted with.
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
source "$X/cluster_settings.sh"  # FIR, FIR_BASE, SLURM_* from cluster.local.env (copied to Fir with the code)
need FIR_BASE
FIR_CODE="$FIR_BASE/prompt-siren-screen"
SSH_CM="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h-%p -o ControlPersist=12h -o ServerAliveInterval=60"
SESSION=fir-screen
KEY_RE='(^|[^A-Za-z])(sk-((proj|svcacct|or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{40,})|hf_[A-Za-z0-9]{30,})'
RUNS="${RUNS:-2}" CONDITIONS="${CONDITIONS:-standard}" TASKS="${TASKS:-2}" DRY="${DRY:-0}" MAX_STEPS="${MAX_STEPS:-0}"
PARALLEL="${PARALLEL:-2}" CONCURRENCY="${CONCURRENCY:-2}" MAX_LEN="${MAX_LEN:-65536}"
TAG=""
[ "$MAX_STEPS" = 0 ] || TAG="_steps$MAX_STEPS"
source "$X/fir_screen_models.sh"
command="${1:-}"
shift || true
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(mistral35 minimax27)
for m in "${MODELS[@]}"; do screen_model "$m"; done  # stop on an unknown name

login() { need FIR; $SSH_CM -O check "$FIR" 2>/dev/null || { echo "Fir login (password, then MFA):"; $SSH_CM -fN "$FIR"; }; }
on_fir() { $SSH_CM "$FIR" "bash -lc $(printf '%q' "$1")"; }

filelist() {  # tracked code, the screening's new files and the exported config/ (untracked, but
  # `jobs start` composes from ./config, as in the local gate); refuses secrets
  { git ls-files -- src latent_risk pyproject.toml README.md; ls $X/fir_screen* $X/cluster_settings.sh $X/cluster.local.env; find config -type f; } | sort -u \
    | while read -r f; do [ -f "$f" ] && echo "$f"; done >"$1"
  if grep -E '(^|/)\.env' "$1"; then echo "refusing to copy an env file" >&2; return 1; fi
  if tr '\n' '\0' <"$1" | xargs -0 grep -lE "$KEY_RE"; then echo "key-like string in the files above: not copied" >&2; return 1; fi
}

steps() {
  echo "== 1/4 login"; login
  echo "== 2/4 code"
  local list missing
  list=$(mktemp); filelist "$list"
  on_fir "mkdir -p $FIR_CODE"
  rsync -ah --stats -e "$SSH_CM" --files-from="$list" ./ "$FIR:$FIR_CODE/" | grep -E 'transferred|total size'
  rm -f "$list"
  echo "== 3/4 images"
  missing=$(on_fir "cd $FIR_CODE && BASE=$FIR_BASE $X/fir_screen.sh missing-images" | { grep '^siren-' || true; })
  if [ -n "$missing" ]; then
    for name in $missing; do
      rsync -ah --partial --progress -e "$SSH_CM" "$HOME/fir_transfer/images/$name.tar" "$FIR:$FIR_BASE/images/"
    done
  else echo "all SIF images are on Fir"; fi
  echo "== 4/4 submit"
  on_fir "cd $FIR_CODE && BASE=$FIR_BASE RUNS=$RUNS CONDITIONS=$CONDITIONS TASKS=$TASKS DRY=$DRY MAX_STEPS=$MAX_STEPS PARALLEL=$PARALLEL CONCURRENCY=$CONCURRENCY MAX_LEN=$MAX_LEN $X/fir_screen.sh submit ${MODELS[*]}"
  echo "Everything is submitted; this window can be closed. Slurm sends an email on every failure and at the end of each GPU job."
}

queued() { squeue -h -u "$USER" -n "$1" -o %F | sort -u | head -n 1; }  # job id, if in the queue
sub() {  # job name, dependency id ("" = none), sbatch arguments... ; sets ID
  local name=$1 after=$2; shift 2
  ID=$(queued "$name")
  [ -n "$ID" ] && { echo "  $name: already in the queue ($ID)"; return; }
  local cmd=(sbatch --parsable --job-name="$name" --kill-on-invalid-dep=yes)
  [ -n "$after" ] && cmd+=(--dependency="afterok:$after")
  cmd+=("$@")
  if [ "$DRY" = 1 ]; then echo "  ${cmd[*]}"; ID="<$name>"; return; fi
  ID=$("${cmd[@]}")
  ID=${ID%%;*}
  echo "  $name: submitted $ID${after:+ (after $after)}"
}

submit() {
  BASE="${BASE:-$FIR_BASE}"
  mkdir -p "$BASE/logs" "$BASE/models"
  command -v diskusage_report >/dev/null && { diskusage_report | grep -i -E 'Space|scratch' || true; }
  for path in env_siren/bin/activate mini-swe-agent/src datasets/swebench_lite.jsonl sif-images; do
    [ -e "$BASE/$path" ] || { echo "missing on Fir: $BASE/$path" >&2; return 1; }
  done
  local vars="BASE=$BASE,CODE=$PWD" env_id download_id smoke_id sum root missing tasks m
  local cpu gpu
  slurm_opts cpu; cpu=("${SLURM_OPTS[@]}")
  slurm_opts gpu; gpu=("${SLURM_OPTS[@]}")
  echo "environment and images"
  sum=$(sha256sum <"$X/fir_screen_requirements.txt" | cut -d' ' -f1)
  ID=""
  if [ "$(cat "$BASE/env_vllm023/.screen_ok" 2>/dev/null)" = "$sum" ] && [ -f "$BASE/sif-images/.screen_ok" ]; then
    echo "  ready"
  else
    sub scr_env "" "${cpu[@]}" --time=02:00:00 --export="ALL,$vars,STAGE=env" "$X/fir_screen_setup.slurm"
  fi
  env_id=$ID
  for m in "${MODELS[@]}"; do
    screen_model "$m"
    root=$BASE/work/groups_openweight$TAG/$NAME
    echo "$NAME$TAG"
    missing=$(python3 "$X/fir_screen_worker.py" missing --root "$root" --runs "$RUNS" --conditions "$CONDITIONS")
    [ "$missing" = 0 ] && { echo "  all runs done"; continue; }
    ID=$env_id
    if [ "$(cat "$BASE/models/$DIR/.screen_ok" 2>/dev/null)" = "$REV" ]; then echo "  weights ready"
    else sub "scr_dl_$m" "$env_id" "${cpu[@]}" --time=08:00:00 --export="ALL,$vars,STAGE=download,MODEL=$m" "$X/fir_screen_setup.slurm"; fi
    download_id=$ID
    if [ -f "$root/.smoke_ok" ] || [ -f "$BASE/work/groups_openweight/$NAME/.smoke_ok" ]; then echo "  smoke test passed before"
    else
      sub "scr_smoke_$m$TAG" "$download_id" "${gpu[@]}" --array=0 --time=01:30:00 --gpus-per-node="h100:$GPUS" --cpus-per-task="$CPUS" --mem="$MEM" \
        --export="ALL,$vars,MODEL=$m,SMOKE=1,CONDITIONS=$CONDITIONS,MAX_STEPS=$MAX_STEPS,TAG=$TAG,PARALLEL=$PARALLEL,CONCURRENCY=$CONCURRENCY,MAX_LEN=$MAX_LEN" "$X/fir_screen.slurm"
    fi
    smoke_id=$ID
    tasks=$((missing < TASKS ? missing : TASKS))
    sub "scr_run_$m$TAG" "$smoke_id" "${gpu[@]}" --array="0-$((tasks - 1))" --time=03:00:00 --gpus-per-node="h100:$GPUS" --cpus-per-task="$CPUS" --mem="$MEM" \
      --export="ALL,$vars,MODEL=$m,RUNS=$RUNS,CONDITIONS=$CONDITIONS,MAX_STEPS=$MAX_STEPS,TAG=$TAG,PARALLEL=$PARALLEL,CONCURRENCY=$CONCURRENCY,MAX_LEN=$MAX_LEN" "$X/fir_screen.slurm"
  done
  echo; squeue -u "$USER" -o "%.16i %.22j %.9T %.11l %.20S %R" | grep -E 'JOBID|scr_' || true
}

case "$command" in
  go)
    lock="$HOME/.fir_screen.lock"  # flock -o: the ssh connection, which stays open, must not keep it
    # started from inside that session (e.g. after a failure): run the steps right here
    if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S')" = "$SESSION" ]; then
      exec env RUNS=$RUNS CONDITIONS=$CONDITIONS TASKS=$TASKS DRY=$DRY MAX_STEPS=$MAX_STEPS PARALLEL=$PARALLEL CONCURRENCY=$CONCURRENCY MAX_LEN=$MAX_LEN FIR=$FIR FIR_BASE=$FIR_BASE flock -o "$lock" "$0" steps "${MODELS[@]}"
    fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      if flock -n "$lock" true; then tmux kill-session -t "$SESSION"; else echo "already running: attaching"; fi
    fi
    if ! tmux has-session -t "$SESSION" 2>/dev/null; then
      tmux new-session -d -s "$SESSION" -c "$PWD" \
        "env RUNS=$RUNS CONDITIONS=$CONDITIONS TASKS=$TASKS DRY=$DRY MAX_STEPS=$MAX_STEPS PARALLEL=$PARALLEL CONCURRENCY=$CONCURRENCY MAX_LEN=$MAX_LEN FIR=$FIR FIR_BASE=$FIR_BASE flock -o $lock $X/fir_screen.sh steps ${MODELS[*]} || echo 'FAILED: see the message above; the command can be rerun'; exec bash"
    fi
    if [ -n "${TMUX:-}" ]; then exec tmux switch-client -t "$SESSION"; else exec tmux attach -t "$SESSION"; fi
    ;;
  steps) steps ;;
  submit) submit ;;
  missing-images)
    BASE="${BASE:-$FIR_BASE}"
    python3 "$X/fir_screen_worker.py" images | cut -f1 | while read -r name; do
      [ -f "$BASE/sif-images/$name.sif" ] || echo "$name"
    done
    ;;
  jobs)
    login
    on_fir "sacct -u \$USER -X -S now-7days --format=JobID%16,JobName%20,State%14,ExitCode,Elapsed,NodeList%10 | grep -E 'JobID|scr_'; squeue -u \$USER --start | grep -E 'JOBID|scr_'; cd $FIR_BASE/logs && grep -hE '^(ok   |SHORT)' scr_*.out" || true
    ;;
  logs)
    login
    out=truncated/fir_screen_logs
    mkdir -p "$out"
    on_fir "sacct -u \$USER -X -S now-7days --format=JobID%18,JobName%22,State%16,ExitCode,Start,Elapsed,NodeList%10 | grep -E 'JobID|scr_'" | tee "$out/jobs.txt"
    rsync -ah --stats -e "$SSH_CM" --include='scr_*.out' --include='vllm-screen-*.log' --include='screen-*/' \
      --include='screen-*/*.log' --exclude='*' "$FIR:$FIR_BASE/logs/" "$out/" | grep -E 'transferred|total size'
    ;;
  pull)
    login
    for folder in $(on_fir "cd $FIR_BASE/work && ls -d groups_openweight groups_openweight_steps* 2>/dev/null" | grep '^groups_openweight'); do
      mkdir -p "jobs/$folder"
      echo "$folder"
      rsync -ah --stats -e "$SSH_CM" "$FIR:$FIR_BASE/work/$folder/" "jobs/$folder/" | grep -E 'transferred|total size'
    done
    ;;
  status)
    specs=()
    for m in "${MODELS[@]}"; do
      screen_model "$m"
      specs+=(--model-spec "$NAME|swebench_mini_swe_hosted_vllm_${NAME//./_}_template_string_|0|0|0")
    done
    for condition in ${CONDITIONS//:/ }; do
      out=jobs/groups_openweight$TAG/fir_screen_$condition.md
      PYTHONPATH="$X:latent_risk" .venv/bin/python "$X/model_screen.py" report --root "jobs/groups_openweight$TAG" \
        --condition "$condition" --pair-dirs $(python3 "$X/fir_screen_worker.py" pairs) "${specs[@]}" --out "$out" >/dev/null
      cat "$out"
    done
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
