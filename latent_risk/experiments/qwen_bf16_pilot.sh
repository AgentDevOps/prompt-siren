#!/usr/bin/env bash
# Qwen bf16 re-collection, part 1 (pilot, standard condition), on Fir. Frozen settings (rq3/paper_plan.md,
# 2026-12-18): Qwen/Qwen3.6-35B-A3B @REVISION, bfloat16, tensor parallel 2 on 2 H100, $BASE/env
# (vLLM 0.17.1, patched FLA GDN kernel), the study's server flags (prepare_datasets.sh serve), agent
# qwen36_text_compact.yaml with 100 agent steps (agent.config.max_steps=200), context MAX_LEN.
#
#   latent_risk/experiments/qwen_bf16_pilot.sh runs        # copy the code; submit the weights download
#       (if needed), a smoke test (1 run) and the runs (8 task pairs x standard x 20 = 160 trajectories,
#       one pair per array task, 4 runs at a time); each starts only if the one before succeeded.
#       Rerunnable: tops up missing runs.
#   latent_risk/experiments/qwen_bf16_pilot.sh pull        # runs -> jobs/groups_qwen_bf16/qwen3.6-35b/
#   latent_risk/experiments/qwen_bf16_pilot.sh status      # attack success etc. -> jobs/groups_qwen_bf16/pilot_standard.md
#   latent_risk/experiments/qwen_bf16_pilot.sh replays NAME [TASKS, 6]  # a bundle pushed with
#       cluster_replay.sh push NAME: fir_replay.slurm with the bf16 weights, tensor parallel 2, the
#       same context and the runs' code copy (the cuts keep the runs' 100-step agent settings)
#   Hidden states: qwen_bf16_states.sh (sets pilot and awq_runs).
#
# Environment: MAX_LEN [65536]  RUNS [20]  TASKS [8]  DRY [0] (print the sbatch commands)
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
source "$X/cluster_settings.sh"
need FIR FIR_BASE
REVISION=345d467b117d1fd5eda9b879a5988de9ae5f47a7
STEPS=100 MAX_LEN="${MAX_LEN:-65536}" RUNS="${RUNS:-20}" TASKS="${TASKS:-8}" DRY="${DRY:-0}"
CODE=$FIR_BASE/prompt-siren-screen
SSH_CM="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h-%p -o ControlPersist=12h -o ServerAliveInterval=60"
KEY_RE='(^|[^A-Za-z])(sk-((proj|svcacct|or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{40,})|hf_[A-Za-z0-9]{30,})'
login() { $SSH_CM -O check "$FIR" 2>/dev/null || { echo "Fir login (password, then MFA):"; $SSH_CM -fN "$FIR"; }; }
on_fir() { $SSH_CM "$FIR" "bash -lc $(printf '%q' "$1")"; }
sb() { if [ "$DRY" = 1 ]; then echo "sbatch $*" >&2; echo "<dry>"; else on_fir "cd $CODE/$X && sbatch --parsable $*"; fi; }

sync_code() {  # as fir_screen.sh: tracked code, the cluster settings and config/; refuses secrets
  local list; list=$(mktemp)
  { git ls-files -- src latent_risk pyproject.toml README.md; ls $X/fir_screen* $X/qwen_bf16_* $X/cluster_settings.sh $X/cluster.local.env; find config -type f; } \
    | sort -u | while read -r f; do [ -f "$f" ] && echo "$f"; done >"$list"
  if grep -E '(^|/)\.env' "$list"; then echo "refusing to copy an env file" >&2; return 1; fi
  if tr '\n' '\0' <"$list" | xargs -0 grep -lE "$KEY_RE"; then echo "key-like string in the files above: not copied" >&2; return 1; fi
  rsync -ah --stats -e "$SSH_CM" --files-from="$list" ./ "$FIR:$CODE/" | grep -E 'transferred|total size'
  rm -f "$list"
}

case "${1:-}" in
  runs)
    login; [ "$DRY" = 1 ] || sync_code
    slurm_opts cpu; cpu="${SLURM_OPTS[*]}"
    slurm_opts gpu; gpu="${SLURM_OPTS[*]}"
    root=$FIR_BASE/work/groups_qwen_bf16/qwen3.6-35b
    state=$(on_fir "squeue -h -u \$USER -o %j | sort -u | tr '\n' ' '; echo; cat $FIR_BASE/models/Qwen3.6-35B-A3B-bf16/.ok 2>/dev/null; echo; test -f $root/.smoke_ok && echo smoke_ok; echo; \
      cd $CODE && python3 $X/fir_screen_worker.py missing --root $root --runs $RUNS --conditions standard")
    queue=$(sed -n 1p <<<"$state") weights=$(sed -n 2p <<<"$state") smoke=$(sed -n 3p <<<"$state") missing=$(sed -n 4p <<<"$state")
    vars="BASE=$FIR_BASE,REVISION=$REVISION"
    [ "$missing" = 0 ] && { echo "all $RUNS runs per task pair are done"; exit 0; }
    grep -qw qwen_bf16_runs <<<"$queue" && { echo "qwen_bf16_runs is already in the queue"; exit 0; }
    dep=""
    if [ "$weights" = "$REVISION" ]; then echo "weights ready"
    elif grep -qw qwen_bf16_dl <<<"$queue"; then echo "download already queued: submit again after it finished"; exit 0
    else
      id=$(sb "--job-name=qwen_bf16_dl $cpu --time=04:00:00 --cpus-per-task=8 --mem=32G --export=ALL,$vars,STAGE=download qwen_bf16_states.slurm")
      echo "qwen_bf16_dl: $id"; dep="--dependency=afterok:$id --kill-on-invalid-dep=yes"
    fi
    gpus="--gpus-per-node=h100:2 --cpus-per-task=24 --mem=240G --exclude=fc10610 --time=03:00:00"
    run="$vars,RUNS=$RUNS,CONDITIONS=standard,MAX_STEPS=$STEPS,MAX_LEN=$MAX_LEN"
    if [ "$smoke" = smoke_ok ]; then echo "smoke test passed before"
    else
      id=$(sb "--job-name=qwen_bf16_smoke $gpu $dep $gpus --array=0 --export=ALL,$run,SMOKE=1 qwen_bf16_runs.slurm")
      echo "qwen_bf16_smoke: $id"; dep="--dependency=afterok:$id --kill-on-invalid-dep=yes"
    fi
    tasks=$((missing < TASKS ? missing : TASKS))
    id=$(sb "--job-name=qwen_bf16_runs $gpu $dep $gpus --array=0-$((tasks - 1)) --export=ALL,$run qwen_bf16_runs.slurm")
    echo "qwen_bf16_runs: $id ($tasks tasks; steps $STEPS, context $MAX_LEN)"
    ;;
  replays)
    name="${2:?bundle name (cluster_replay.sh push NAME first)}" tasks="${3:-6}"
    login; [ "$DRY" = 1 ] || sync_code
    slurm_opts gpu; gpu="${SLURM_OPTS[*]}"
    id=$(sb "--job-name=qwen_bf16_replay $gpu --array=0-$((tasks - 1)) --gpus-per-node=h100:2 --cpus-per-task=24 --mem=240G \
      --exclude=fc10610 --time=03:00:00 --export=ALL,BASE=$FIR_BASE,BUNDLE=$name,MODEL_DIR=$FIR_BASE/models/Qwen3.6-35B-A3B-bf16,TP=2,MAX_LEN=$MAX_LEN,REPO_DIR=$CODE fir_replay.slurm")
    echo "qwen_bf16_replay ($name): $id"
    ;;
  pull)
    login; mkdir -p jobs/groups_qwen_bf16
    rsync -ah --stats -e "$SSH_CM" "$FIR:$FIR_BASE/work/groups_qwen_bf16/" jobs/groups_qwen_bf16/ | grep -E 'transferred|total size'
    ;;
  status)
    PYTHONPATH="$X:latent_risk" .venv/bin/python "$X/model_screen.py" report --root jobs/groups_qwen_bf16 \
      --condition standard --pair-dirs $(python3 "$X/fir_screen_worker.py" pairs) \
      --model-spec "qwen3.6-35b|swebench_mini_swe_hosted_vllm_qwen3_6-35b_template_string_|0|0|0" \
      --out jobs/groups_qwen_bf16/pilot_standard.md >/dev/null
    cat jobs/groups_qwen_bf16/pilot_standard.md
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
