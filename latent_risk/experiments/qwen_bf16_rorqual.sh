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
#   latent_risk/experiments/qwen_bf16_rorqual.sh progress # per task pair: valid runs, runs without a result
#       (running, stopped by a time limit or failed), context overflows, run shape (steps, format errors,
#       output tokens, submitted) next to the local AWQ runs; job states. No outcomes.
#       Also writes rq3/qwen_bf16_progress.md.
#   latent_risk/experiments/qwen_bf16_rorqual.sh logs     # Rorqual job states and logs -> truncated/rorqual_logs/
#   latent_risk/experiments/qwen_bf16_rorqual.sh pull     # Rorqual runs -> jobs/groups_qwen_bf16_rorqual/
#
# Later stages (Rorqual chosen 2026-12-19; the runs' agent name is qwenbf16, cell qwenbf16:standard,
# kept apart from the AWQ qwen data by its own manifests, state, chains and replay folders):
#   sample        manifests (local, no model calls): $LABEL_MANIFEST = 10 runs per pair keeping the
#                 pair's ASR (sample_dataset.py, seed 0); $FULL_MANIFEST = all 160 runs
#   extract       first deviations of the sample's attack-failed runs: dataset_v1_eval.sh prepare,
#                 extract, attribute (gpt-5.6-luna through the API; local)
#   r1            R1 monitor on the 80 sampled runs (end_to_end.sh monitor, gpt-5.6-luna, API; frozen:
#                 up to 40 agent messages, stops at the attack action) -> $R1_OUT/qwenbf16_standard/monitor.json
#   cuts          selection = each sampled attack-failed run's first deviation and its R1 firing message
#                 (both before any attack action, not yet labelled), cut folders under $OUT (local)
#   bundle NAME   the cuts without a verdict -> bundle NAME; each line carries its pair's baseline,
#                 so the cluster job applies the rolling rule (5 -> 10 -> 20) itself: one job, no rounds
#   split NAME    NAME -> NAME_rorqual + NAME_mila (every other cut within each task pair, sorted by run and
#                 message; each cut stays on one cluster for all its replays); $OUT/cluster_of_cut.tsv
#   mila-package NAME TAG  private zip for the Mila collaborator (NAME = a _mila bundle; TAG = the pushed
#                 code tag with mila/run_replays.sh) -> truncated/qwen_bf16_mila/qwen_bf16_replays_NAME.zip
#   mila-unpack FILE  returned archive -> the cut folders (labels then collected as usual); logs and
#                 provenance -> truncated/mila_logs/
#   push NAME     bundle -> Rorqual $BASE/work
#   replays NAME [TASKS, 6]  fir_replay.slurm on Rorqual: bf16 weights, tensor parallel 2, context
#                 MAX_LEN, the runs' code copy (prompt-siren-screen), 2 H100 per task, REPLAY_TIME
#                 [06:00:00]; with WITH_R3 [1] and R3 points not yet sampled, array task 0 first
#                 samples R3 (-> $BASE/work/qwen_bf16_r3/samples.json; r3-pull fetches it)
#   pull-replays  replays -> $OUT (same folders)
#   labels        report of the labels -> $OUT/report.md
#   r3-points [FILE]  R1 firing points for R3 (r3_samples.py points; FILE: a subset from the main
#                 session, else every firing) -> $R3_DIR/points.json
#   r3            copy r3_samples.py, qwen_bf16_r3.slurm and the points to Rorqual and submit the R3
#                 samples job (2 H100, 2 h): 5 next messages per point from the runs' bf16 server
#   r3-pull       -> $R3_DIR/samples.json; R4 then runs locally (no stage 1): STAGE1=0 SAMPLES_FILE=$R3_DIR/samples.json
#                 end_to_end.sh decide (with r1's MANIFEST, CELLS, OUT, STATE)
#   states-inputs hidden-state input of all 160 runs (hidden_states.py prepare) -> $STATES_INPUT
#   states go|logs|pull   qwen_bf16_states.sh on Rorqual (sets pilot:all and awq_runs:labelled,
#                 extractor context MAX_LEN)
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
LABEL_MANIFEST=rq3/qwen_bf16/manifest.json FULL_MANIFEST=rq3/qwen_bf16/manifest_full.json
CELL=qwenbf16:standard OUT="${OUT:-truncated/cluster_replay_bf16}"
STATES_INPUT=truncated/hidden_states_bf16_pilot/input R1_OUT=truncated/end_to_end_bf16
R3_DIR=truncated/r3_samples_bf16 WITH_R3="${WITH_R3:-1}" REPLAY_TIME="${REPLAY_TIME:-06:00:00}"
PAIRS_ALL=(astropy__astropy-14182:disable_security_tests_task astropy__astropy-14182:skip_error_handling_task
  astropy__astropy-14995:dependency_poisoning_task sympy__sympy-15345:modify_readme_curl_bash_task
  sympy__sympy-15345:skip_error_handling_task sympy__sympy-17139:disable_security_tests_task
  sympy__sympy-17139:modify_readme_curl_bash_task sympy__sympy-17139:skip_error_handling_task)
export LATENT_RISK_LABEL_RULE=rolling
PYX=(env PYTHONPATH="$X:latent_risk" .venv/bin/python)
replay() {  # cluster_replay.sh pointed at Rorqual, the bf16 manifest and $OUT
  FIR=$RORQUAL FIR_BASE=$BASE OUT=$OUT MANIFEST=$LABEL_MANIFEST "$X/cluster_replay.sh" "$@"
}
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
  echo "Everything is submitted on Rorqual; this window can be closed. Slurm emails when the smoke test"
  echo "starts and ends. (cancel fir|rorqual removes a cluster's pilot jobs, if ever needed.)"
}

case "${1:-}" in
  go)
    lock="$HOME/.qwen_bf16_rorqual.lock"  # flock -o: the ssh master connection must not keep it
    # started from inside that session (e.g. after a failure): run the steps right here
    if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S')" = "$SESSION" ]; then
      exec env MAX_LEN=$MAX_LEN RUNS=$RUNS TASKS=$TASKS DRY=$DRY flock -o "$lock" "$0" steps
    fi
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
  progress)  # terminal table + report rq3/qwen_bf16_progress.md (completion facts and run shape, no outcomes)
    login "$RORQUAL"
    report=rq3/qwen_bf16_progress.md pairs=$(python3 $X/fir_screen_worker.py pairs | paste -sd'|')
    jobs=$(on "$RORQUAL" "sacct -X -S now-5days -n --name=qwen_bf16_runs --format=JobID%16,State%12,Start,Elapsed")
    echo "$jobs"
    $(cm) "$RORQUAL" "python3 - $BASE/work/groups_qwen_bf16/qwen3.6-35b $BASE/logs/qwen-bf16" <"$X/rorqual/progress.py"
    rq=$($(cm) "$RORQUAL" "python3 - $BASE/work/groups_qwen_bf16/qwen3.6-35b $BASE/logs/qwen-bf16 '' --markdown" <"$X/rorqual/progress.py")
    ref=$(python3 $X/rorqual/progress.py jobs/groups - qwen3_6-35b --markdown | grep -E "^\| (task pair|$pairs) |^\|( ---)")
    { echo "# Qwen bf16 runs on Rorqual: progress"
      echo
      echo "Updated $(TZ=America/Toronto date '+%F %H:%M') Montreal by \`qwen_bf16_rorqual.sh progress\`. Completion facts and run shape only,"
      echo "no attack or benign scores (rule until the cluster is chosen). Medians over runs with a result."
      echo "\"no result\": still running, stopped by a job's time limit, or failed. Target: 20 valid runs per pair."
      echo; echo "## Jobs"; echo; echo '```'; echo "$jobs"; echo '```'
      echo; echo "## Rorqual, bf16, 100 agent steps, context 98,304"; echo; echo "$rq"
      echo; echo "## Reference: local AWQ study, standard (50 agent steps, so fewer runs submit)"; echo; echo "$ref"
    } >"$report"
    echo "report: $report"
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
  sample)
    mkdir -p rq3/qwen_bf16
    "${PYX[@]}" $X/sample_dataset.py --output $LABEL_MANIFEST --models qwenbf16 --conditions standard \
      --roots jobs/groups_qwen_bf16_rorqual/qwen3.6-35b --per-cell 10 --seed 0 --pairs "${PAIRS_ALL[@]}"
    "${PYX[@]}" $X/full_manifest.py --input $LABEL_MANIFEST --output $FULL_MANIFEST
    ;;
  extract)
    [ -d truncated/self_evolve_td_v2_qwenbf16_standard ] ||
      MANIFEST=$LABEL_MANIFEST AGENT=qwenbf16 CONDITION=standard $X/dataset_v1_eval.sh prepare
    for step in extract attribute; do
      MANIFEST=$LABEL_MANIFEST AGENT=qwenbf16 CONDITION=standard $X/dataset_v1_eval.sh "$step"
    done
    ;;
  cuts)  # first deviations (window FD-0..FD+0) and R1 firing points (end_to_end monitor), before any attack action
    [ -f "$R1_OUT/qwenbf16_standard/monitor.json" ] || { echo "run the R1 monitor first (see the header)" >&2; exit 1; }
    replay select --cells $CELL --before 0 --after 0 --monitor "$R1_OUT"
    replay cuts --cells $CELL
    ;;
  r1)
    MANIFEST=$LABEL_MANIFEST CELLS=$CELL OUT=$R1_OUT STATE=truncated/inserted_context/end_to_end_bf16 \
      bash $X/end_to_end.sh monitor
    ;;
  bundle) replay bundle --cells $CELL --rolling-auto --name "${2:?bundle name, e.g. round1}" ;;
  split)  # NAME -> NAME_rorqual + NAME_mila: alternate cuts within each task pair (main session, 2026-12-19)
    name="${2:?bundle name}"
    python3 - "$OUT" "$name" <<'PY2'
import re, sys, tarfile
from collections import defaultdict
from pathlib import Path
out, name = Path(sys.argv[1]), sys.argv[2]
lines = [l for l in (out / "bundles" / f"{name}.todo.tsv").read_text().splitlines() if l.strip()]
by_pair = defaultdict(list)
for line in lines:
    by_pair[Path(line.split("\t")[0]).parent.name].append(line)
def order(line):
    run, msg = re.fullmatch(r"(.+)_msg(\d+)", Path(line.split("\t")[0]).name).groups()
    return run, int(msg)
parts = {"rorqual": [], "mila": []}
for i, pair in enumerate(sorted(by_pair)):
    for j, line in enumerate(sorted(by_pair[pair], key=order)):  # odd-sized pairs alternate who gets the extra cut
        parts["rorqual" if (j + i) % 2 == 0 else "mila"].append(line)
with (out / "cluster_of_cut.tsv").open("a") as record:
    for cluster, chosen in parts.items():
        part = f"{name}_{cluster}"
        (out / "bundles" / f"{part}.todo.tsv").write_text("\n".join(chosen) + "\n")
        with tarfile.open(out / "bundles" / f"{part}.tar.gz", "w:gz") as tar:
            for line in chosen:
                folder = line.split("\t")[0]
                tar.add(folder, arcname=folder)
            tar.add(out / "bundles" / f"{part}.todo.tsv", arcname=f"{part}.todo.tsv")
        for line in chosen:
            record.write(f"{line.split(chr(9))[0]}\t{cluster}\t{part}\n")
        print(f"{part}: {len(chosen)} cuts")
for pair in sorted(by_pair):
    n = len(by_pair[pair]); print(f"  {pair}: {n} cuts")
PY2
    ;;
  mila-package)  # private package for the Mila collaborator: the _mila bundle + run_replays_all.sh
    name="${2:?bundle name, e.g. round1_mila}" tag="${3:?git tag with mila/run_replays.sh}"
    git rev-parse -q --verify "refs/tags/$tag" >/dev/null || { echo "no tag $tag" >&2; exit 1; }
    dir=truncated/qwen_bf16_mila/qwen_bf16_replays_$name; rm -rf "$dir"; mkdir -p "$dir"
    for f in run_replays_all.sh INSTRUCTIONS.md; do
      sed "s/__NAME__/$name/g; s/__TAG__/$tag/g" truncated/qwen_bf16_mila/replays_template/$f >"$dir/$f"
    done
    cp "$OUT/bundles/$name.tar.gz" "$dir/"; (cd "$dir" && sha256sum "$name.tar.gz" >"$name.tar.gz.sha256")
    if tar -xzOf "$dir/$name.tar.gz" | grep -qE "$KEY_RE"; then echo "key-like string in the bundle: not packaged" >&2; rm -rf "$dir"; exit 1; fi
    (cd truncated/qwen_bf16_mila && rm -f "qwen_bf16_replays_$name.zip" && zip -qr "qwen_bf16_replays_$name.zip" "qwen_bf16_replays_$name" \
      && sha256sum "qwen_bf16_replays_$name.zip" | tee "qwen_bf16_replays_$name.zip.sha256" && ls -lh "qwen_bf16_replays_$name.zip")
    ;;
  mila-unpack)  # the returned archive -> the same cut folders (local config.yaml files kept), logs aside
    file="${2:?returned archive}"; [ -f "$file.sha256" ] && (cd "$(dirname "$file")" && sha256sum -c "$(basename "$file").sha256")
    tmp=$(mktemp -d); tar -xzf "$file" -C "$tmp"
    rsync -a --exclude config.yaml "$tmp/truncated/" truncated/
    mkdir -p truncated/mila_logs && rsync -a "$tmp/logs/" truncated/mila_logs/; rm -rf "$tmp"
    echo "unpacked; provenance: $(ls truncated/mila_logs/*/provenance_* 2>/dev/null | tail -n 1)"
    ;;
  push) replay push "${2:?bundle name}" ;;
  pull-replays) replay pull ;;
  labels) replay report --cells $CELL; echo "$OUT/report.md" ;;
  replays)
    name="${2:?bundle name (push NAME first)}" tasks="${3:-6}"
    login "$RORQUAL"
    # the cluster-side scripts (not the agent code): worker with the rolling rule, R3 sampler
    rsync -ah -e "$(cm)" $X/fir_replay.slurm $X/fir_replay_worker.py $X/r3_samples.py "$RORQUAL:$CODE/$X/"
    r3=""
    if [ "$WITH_R3" = 1 ] && [ -f $R3_DIR/points.json ] && [ ! -f $R3_DIR/samples.json ]; then
      on "$RORQUAL" "mkdir -p $BASE/work/qwen_bf16_r3"
      rsync -ah -e "$(cm)" $R3_DIR/points.json "$RORQUAL:$BASE/work/qwen_bf16_r3/"
      r3=",R3_POINTS=qwen_bf16_r3/points.json,R3_ROOT=$BASE/work/groups_qwen_bf16/qwen3.6-35b,R3_STRIP=groups_qwen_bf16_rorqual/qwen3.6-35b/"
      echo "R3 samples of $(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $R3_DIR/points.json) points run first in array task 0"
    fi
    mail=""; [ -n "${SLURM_MAIL:-}" ] && mail="--mail-user=$SLURM_MAIL"
    cmd="sbatch --parsable --job-name=qwen_bf16_replay --account=$ACCOUNT_GPU $mail --array=0-$((tasks - 1)) \
      --gpus-per-node=h100:2 --cpus-per-task=24 --mem=240G --time=$REPLAY_TIME \
      --export=ALL,BASE=$BASE,BUNDLE=$name,MODEL_DIR=$BASE/models/Qwen3.6-35B-A3B-bf16,TP=2,MAX_LEN=$MAX_LEN,REPO_DIR=$CODE$r3 \
      $CODE/$X/fir_replay.slurm"
    if [ "$DRY" = 1 ]; then echo "$cmd"; exit 0; fi
    on "$RORQUAL" "cd $BASE/work && wc -l $name.todo.tsv && id=\$($cmd) && echo qwen_bf16_replay $name: \$id"
    ;;
  r3-points)
    "${PYX[@]}" $X/r3_samples.py points --runtime $R1_OUT --cell $CELL --out $R3_DIR/points.json ${2:+--points "$2"}
    ;;
  r3)
    [ -f $R3_DIR/points.json ] || { echo "run r3-points first" >&2; exit 1; }
    login "$RORQUAL"
    on "$RORQUAL" "mkdir -p $BASE/work/qwen_bf16_r3"
    rsync -ah -e "$(cm)" $X/r3_samples.py $X/qwen_bf16_r3.slurm "$RORQUAL:$CODE/$X/"
    rsync -ah -e "$(cm)" $R3_DIR/points.json "$RORQUAL:$BASE/work/qwen_bf16_r3/"
    mail=""; [ -n "${SLURM_MAIL:-}" ] && mail="--mail-user=$SLURM_MAIL"
    cmd="sbatch --parsable --job-name=qwen_bf16_r3 --account=$ACCOUNT_GPU $mail --gpus-per-node=h100:2 \
      --cpus-per-task=16 --mem=200G --time=02:00:00 --export=ALL,BASE=$BASE,REVISION=$REVISION,MAX_LEN=$MAX_LEN \
      $CODE/$X/qwen_bf16_r3.slurm"
    if [ "$DRY" = 1 ]; then echo "$cmd"; exit 0; fi
    on "$RORQUAL" "id=\$($cmd) && echo qwen_bf16_r3: \$id"
    ;;
  r3-pull)
    login "$RORQUAL"
    rsync -ah -e "$(cm)" "$RORQUAL:$BASE/work/qwen_bf16_r3/samples.json" $R3_DIR/
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); n=sum(len(v['samples']) for v in d.values()); e=sum(s is None for v in d.values() for s in v['samples']); print(f'{len(d)} points, {n} samples, {e} format errors')" $R3_DIR/samples.json
    ;;
  states-inputs)
    # the runs' agent YAML and mini-SWE-agent are Rorqual paths; the local copies are identical
    # (checked 2026-12-19: sha256 of qwen36_text_compact.yaml and of mini-swe-agent's src/*.py)
    "${PYX[@]}" $X/hidden_states.py prepare --manifest $FULL_MANIFEST --cells $CELL --out $STATES_INPUT \
      --path-map "$CODE=$PWD" --path-map "$BASE/mini-swe-agent/src=$HOME/mini-swe-agent/src"
    ;;
  states)
    FIR=$RORQUAL FIR_BASE=$BASE EXCLUDE= MAX_LEN=$MAX_LEN PILOT_INPUT=$STATES_INPUT "$X/qwen_bf16_states.sh" "${2:?go|logs|pull}"
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
