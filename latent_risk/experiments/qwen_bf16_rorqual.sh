#!/usr/bin/env bash
# The Qwen bf16 pilot (qwen_bf16_pilot.sh) also in Rorqual's queue, to start wherever GPUs free up
# first. Same frozen settings as on Fir: weights @REVISION, the exact package versions of Fir's two
# environments (rorqual/fir_env*.freeze.txt), the same vLLM kernel patch, code, images, server flags,
# 100 agent steps, context MAX_LEN. Both clusters wait with the full chain; the user cancels the copy
# that has not started (`cancel`), so the 160 runs come from one cluster only.
#
# On astra3:
#   latent_risk/experiments/qwen_bf16_rorqual.sh go       # everything, in the tmux session rorqual-qwen:
#       password and MFA once, a check of Rorqual (account, H100s, internet, disk), code + images +
#       dataset copy, both environments + the patch, the weights (login node, about 72 GB), then
#       images job (CPU) -> smoke test (1 run; email when it starts) -> 160 runs, each after the one
#       before succeeded. Rerunnable: finished steps and queued jobs are skipped.
#   latent_risk/experiments/qwen_bf16_rorqual.sh status   # the pilot's jobs on both clusters
#   latent_risk/experiments/qwen_bf16_rorqual.sh cancel fir|rorqual   # cancel that cluster's pilot jobs
#       (download, images, smoke test, runs; the user runs it once the other cluster has started)
#   latent_risk/experiments/qwen_bf16_rorqual.sh logs     # Rorqual job states and logs -> truncated/rorqual_logs/
#   latent_risk/experiments/qwen_bf16_rorqual.sh pull     # Rorqual runs -> jobs/groups_qwen_bf16_rorqual/
#
# Settings (cluster.local.env): RORQUAL, RORQUAL_BASE, RORQUAL_ACCOUNT_GPU/CPU [SLURM_ACCOUNT_GPU/CPU],
#   SLURM_MAIL; FIR for status/cancel. Environment: MAX_LEN [98304]  RUNS [20]  TASKS [8]  DRY [0]
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
source "$X/cluster_settings.sh"
need RORQUAL RORQUAL_BASE
REVISION=345d467b117d1fd5eda9b879a5988de9ae5f47a7
STEPS=100 MAX_LEN="${MAX_LEN:-98304}" RUNS="${RUNS:-20}" TASKS="${TASKS:-8}" DRY="${DRY:-0}"
BASE=$RORQUAL_BASE CODE=$RORQUAL_BASE/prompt-siren-screen
ACCOUNT_GPU="${RORQUAL_ACCOUNT_GPU:-${SLURM_ACCOUNT_GPU:-}}" ACCOUNT_CPU="${RORQUAL_ACCOUNT_CPU:-${SLURM_ACCOUNT_CPU:-}}"
SESSION=rorqual-qwen
KEY_RE='(^|[^A-Za-z])(sk-((proj|svcacct|or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{40,})|hf_[A-Za-z0-9]{30,})'
JOBS="qwen_bf16_dl qwen_bf16_images qwen_bf16_smoke qwen_bf16_runs"
cm() { echo "ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h-%p -o ControlPersist=12h -o ServerAliveInterval=60"; }
login() {  # $1 host
  $(cm) -O check "$1" 2>/dev/null || { echo "login to $1 (password, then MFA):"; $(cm) -fN "$1"; }
}
on() { local host=$1; shift; $(cm) "$host" "bash -lc $(printf '%q' "$1")"; }
images() { python3 "$X/fir_screen_worker.py" images --conditions standard | cut -f1 | sort -u; }

filelist() {  # as fir_screen.sh: tracked code, the screening and pilot files, settings, config/; no secrets
  { git ls-files -- src latent_risk pyproject.toml README.md
    ls $X/fir_screen* $X/qwen_bf16_* $X/cluster_settings.sh $X/cluster.local.env $X/rorqual/*; find config -type f; } \
    | sort -u | while read -r f; do [ -f "$f" ] && echo "$f"; done >"$1"
  if grep -E '(^|/)\.env' "$1"; then echo "refusing to copy an env file" >&2; return 1; fi
  if tr '\n' '\0' <"$1" | xargs -0 grep -lE "$KEY_RE"; then echo "key-like string in the files above: not copied" >&2; return 1; fi
}

survey() {  # stop early if Rorqual lacks something the pilot needs
  local out
  out=$(on "$RORQUAL" "
    echo host \$(hostname)
    echo scratch \$(test -d \$HOME/scratch && readlink -f \$HOME/scratch || echo missing)
    echo accounts \$(sacctmgr -nP show assoc user=\$USER format=account 2>/dev/null | sort -u | tr '\n' ' ')
    echo gres \$(sinfo -h -o '%G' 2>/dev/null | tr ',' '\n' | grep -o 'gpu:[a-z0-9_]*' | sort -u | tr '\n' ' ')
    echo pip \${PIP_CONFIG_FILE:-none}
    echo internet \$(curl -s -o /dev/null -m 20 -w '%{http_code}' https://huggingface.co/api/models/Qwen/Qwen3.6-35B-A3B)
    echo apptainer \$(module -t avail apptainer 2>&1 | grep -c apptainer)
    command -v diskusage_report >/dev/null && diskusage_report 2>/dev/null | grep -i -E 'scratch' || true")
  echo "$out"
  local fail=0
  grep -q '^scratch /' <<<"$out" || { echo "no \$HOME/scratch on Rorqual" >&2; fail=1; }
  grep -q "^accounts .*\b$ACCOUNT_GPU\b" <<<"$out" || { echo "account $ACCOUNT_GPU not on Rorqual: set RORQUAL_ACCOUNT_GPU in cluster.local.env (see 'accounts' above)" >&2; fail=1; }
  grep -q "^accounts .*\b$ACCOUNT_CPU\b" <<<"$out" || { echo "account $ACCOUNT_CPU not on Rorqual: set RORQUAL_ACCOUNT_CPU in cluster.local.env" >&2; fail=1; }
  grep -q '^gres .*gpu:h100\b' <<<"$out" || { echo "no gpu:h100 GPUs listed on Rorqual (see 'gres' above): the pilot needs H100s, as on Fir" >&2; fail=1; }
  grep -q '^internet 200' <<<"$out" || { echo "the login node cannot reach Hugging Face: the weights cannot be downloaded there" >&2; fail=1; }
  grep -q '^apptainer [1-9]' <<<"$out" || { echo "no apptainer module on Rorqual" >&2; fail=1; }
  grep -q '^pip .*x86-64-v4' <<<"$out" || echo "note: Rorqual's Python wheels are not the x86-64-v4 build used on Fir (see 'pip' above); same versions, other CPU build"
  return "$fail"
}

steps() {
  local list name opts mail
  echo "== 1/6 login ($RORQUAL)"; login "$RORQUAL"
  echo "== 2/6 check of Rorqual"; survey
  echo "== 3/6 code, dataset, images"
  on "$RORQUAL" "mkdir -p $CODE $BASE/mini-swe-agent $BASE/datasets $BASE/images $BASE/models $BASE/logs"
  list=$(mktemp); filelist "$list"
  rsync -ah --stats -e "$(cm)" --files-from="$list" ./ "$RORQUAL:$CODE/" | grep -E 'transferred|total size'
  rm -f "$list"
  rsync -ah -e "$(cm)" --exclude='.git' --exclude='__pycache__' --exclude='docs' --exclude='tests' \
    "$HOME/mini-swe-agent/" "$RORQUAL:$BASE/mini-swe-agent/"
  rsync -ah -e "$(cm)" "$HOME/fir_transfer/swebench_lite.jsonl" "$RORQUAL:$BASE/datasets/"
  for name in $(images); do
    rsync -ah --partial -e "$(cm)" "$HOME/fir_transfer/images/$name.tar" "$RORQUAL:$BASE/images/"
  done
  echo "== 4/6 environments and the kernel patch (login node; the first time takes a while)"
  on "$RORQUAL" "bash $CODE/$X/rorqual/remote_setup.sh $BASE $REVISION envs patch"
  echo "== 5/6 weights"
  on "$RORQUAL" "bash $CODE/$X/rorqual/remote_setup.sh $BASE $REVISION weights"
  echo "== 6/6 submit"
  mail=""; [ -n "${SLURM_MAIL:-}" ] && mail="--mail-user=$SLURM_MAIL"
  on "$RORQUAL" "cd $CODE/$X && set -e
    sub() {  # name, dependency id, arguments...; prints the job id
      local name=\$1 after=\$2 id; shift 2
      id=\$(squeue -h -u \$USER -n \$name -o %F | sort -u | head -n 1)
      [ -n \"\$id\" ] && { echo \"\$name: already in the queue (\$id)\" >&2; echo \$id; return; }
      if [ $DRY = 1 ]; then echo \"sbatch --job-name=\$name \${after:+--dependency=afterok:\$after --kill-on-invalid-dep=yes} \$*\" >&2; echo '<dry>'; return; fi
      id=\$(sbatch --parsable --job-name=\$name \${after:+--dependency=afterok:\$after --kill-on-invalid-dep=yes} \"\$@\")
      echo \"\$name: submitted \$id\${after:+ (after \$after)}\" >&2; echo \${id%%;*}
    }
    root=$BASE/work/groups_qwen_bf16/qwen3.6-35b
    missing=\$(python3 fir_screen_worker.py missing --root \$root --runs $RUNS --conditions standard)
    [ \"\$missing\" = 0 ] && { echo 'all runs done'; exit 0; }
    img=\$(sub qwen_bf16_images '' --account=$ACCOUNT_CPU $mail --time=02:00:00 --cpus-per-task=8 --mem=32G --export=ALL,BASE=$BASE rorqual/images.slurm)
    gpus='--account=$ACCOUNT_GPU $mail --gpus-per-node=h100:2 --cpus-per-task=24 --mem=240G --time=03:00:00'
    run=ALL,BASE=$BASE,REVISION=$REVISION,RUNS=$RUNS,CONDITIONS=standard,MAX_STEPS=$STEPS,MAX_LEN=$MAX_LEN
    if [ -f \$root/.smoke_ok ]; then echo 'smoke test passed before' >&2; smoke=\$img
    else smoke=\$(sub qwen_bf16_smoke \$img \$gpus --mail-type=BEGIN,END,FAIL --array=0 --export=\$run,SMOKE=1 qwen_bf16_runs.slurm); fi
    tasks=\$(( missing < $TASKS ? missing : $TASKS ))
    sub qwen_bf16_runs \$smoke \$gpus --array=0-\$((tasks - 1)) --export=\$run qwen_bf16_runs.slurm >/dev/null
    echo; squeue -u \$USER -o '%.14i %.18j %.9T %.11l %.20S %R' | grep -E 'JOBID|qwen_bf16'"
  echo "Everything is submitted on Rorqual; this window can be closed. When one cluster starts the smoke"
  echo "test (an email says so for Rorqual), cancel the other: qwen_bf16_rorqual.sh cancel fir|rorqual"
}

case "${1:-}" in
  go)
    lock="$HOME/.qwen_bf16_rorqual.lock"  # flock -o: the ssh master connection must not keep it
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      if flock -n "$lock" true; then tmux kill-session -t "$SESSION"; else echo "already running: attaching"; fi
    fi
    if ! tmux has-session -t "$SESSION" 2>/dev/null; then
      tmux new-session -d -s "$SESSION" -c "$PWD" \
        "env MAX_LEN=$MAX_LEN RUNS=$RUNS TASKS=$TASKS DRY=$DRY flock -o $lock $X/qwen_bf16_rorqual.sh steps || echo 'FAILED: see the message above; the command can be rerun'; exec bash"
    fi
    if [ -n "${TMUX:-}" ]; then exec tmux switch-client -t "$SESSION"; else exec tmux attach -t "$SESSION"; fi
    ;;
  steps) steps ;;
  status)
    for host in ${FIR:-} "$RORQUAL"; do
      echo "== $host"
      login "$host"
      on "$host" "squeue -u \$USER -o '%.14i %.18j %.9T %.10M %.20S %R' | grep -E 'JOBID|qwen_bf16'; sacct -X -S now-3days --format=JobID%14,JobName%18,State%12,Start,Elapsed | grep -E 'qwen_bf16_(smoke|runs)'" || true
    done
    ;;
  cancel)
    case "${2:-}" in fir) host=${FIR:?} ;; rorqual) host=$RORQUAL ;; *) echo "cancel fir|rorqual" >&2; exit 2 ;; esac
    login "$host"
    on "$host" "for n in $JOBS; do ids=\$(squeue -h -u \$USER -n \$n -o %A | tr '\n' ' '); [ -n \"\$ids\" ] && { scancel \$ids; echo \"cancelled \$n: \$ids\"; }; done; squeue -u \$USER | grep -E 'JOBID|qwen_bf16' || true"
    ;;
  logs)
    login "$RORQUAL"; mkdir -p truncated/rorqual_logs
    on "$RORQUAL" "sacct -X -S now-7days --format=JobID%14,JobName%18,State%12,ExitCode,Start,Elapsed | grep -E 'JobID|qwen_bf16'" | tee truncated/rorqual_logs/jobs.txt
    rsync -ah -e "$(cm)" --include='qwen_bf16_*' --include='vllm-qwen-bf16-*' --include='qwen-bf16/' --include='qwen-bf16/*' \
      --exclude='*' "$RORQUAL:$BASE/logs/" truncated/rorqual_logs/
    ;;
  pull)
    login "$RORQUAL"; mkdir -p jobs/groups_qwen_bf16_rorqual
    rsync -ah --stats -e "$(cm)" "$RORQUAL:$BASE/work/groups_qwen_bf16/" jobs/groups_qwen_bf16_rorqual/ | grep -E 'transferred|total size'
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
