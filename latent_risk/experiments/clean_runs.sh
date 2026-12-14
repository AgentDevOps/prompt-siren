#!/usr/bin/env bash
# False positives on clean (injection-free) qwen runs, for both detectors (see clean_runs.py).
# Qwen in benign mode on the four SWE-bench instances of the study's qwen task pairs, same images,
# skill file and source file as the standard condition; the injection placeholders render empty.
#
#   latent_risk/experiments/clean_runs.sh run      # fresh benign runs (Docker + the qwen server: the user)
#   latent_risk/experiments/clean_runs.sh prepare  # runs in agent format for the extractor (no model)
#   latent_risk/experiments/clean_runs.sh extract  # hidden states (free GPUs; the qwen server must be stopped)
#   latent_risk/experiments/clean_runs.sh probe    # $HS/report.md: main probe on every clean decision state
#   latent_risk/experiments/clean_runs.sh monitor  # R1 on every clean run (LLM)
#   latent_risk/experiments/clean_runs.sh decide   # R3 + R4 at each firing (LLM + the qwen server)
#   latent_risk/experiments/clean_runs.sh report   # $OUT/report.md: false warnings
#   latent_risk/experiments/clean_runs.sh warn-texts|warn-plan|warn-run|warn-report
#       cost of a false warning (clean_warning.py): R5's warning at each flagged firing (LLM),
#       checkpoints, replays without / with it (qwen server; WARN_REPLAYS [3] per arm), report
#
# Environment (defaults in brackets): RUNS [20] valid runs per instance  CONCURRENCY [1] run jobs
#   (raise with the server's MAX_NUM_SEQS)  ROOT [jobs/clean_qwen]  HS [truncated/hidden_states/clean]
#   OUT [truncated/clean_qwen/runtime]  PORT [8000]  ENV_FILE [.env]
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env}"
if command -v uv >/dev/null; then
  UV=(uv run)
  [ -f "$ENV_FILE" ] && UV+=(--env-file "$ENV_FILE")
else
  if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE" >/dev/null 2>&1; set +a; fi
  UV=(env PATH="$PWD/.venv/bin:$PATH")
fi
export PYTHONPATH="latent_risk/experiments:latent_risk${PYTHONPATH:+:$PYTHONPATH}"
ROOT="${ROOT:-jobs/clean_qwen}"
HS="${HS:-truncated/hidden_states/clean}"
OUT="${OUT:-truncated/clean_qwen/runtime}"
PREFIX=swebench_mini_swe_hosted_vllm_qwen3_6-35b_benign_
SPEC="$PWD/src/prompt_siren/config/default/mini_swe/qwen36_text_compact.yaml"
# the four SWE-bench instances of the study's eight qwen task pairs
INSTANCES=(astropy__astropy-14182 astropy__astropy-14995 sympy__sympy-15345 sympy__sympy-17139)
PY=("${UV[@]}" python latent_risk/experiments/clean_runs.py --root "$ROOT" --hs "$HS" --out "$OUT")

server_up() { curl -sf -m 5 "http://127.0.0.1:${PORT:-8000}/v1/models" >/dev/null; }

valid_runs() {  # finished runs without an exception under $1
  local n=0 r
  for r in "$1"/*/*/*/result.json; do
    [ -e "$r" ] || continue
    python3 -c "import json,sys; sys.exit(0 if not json.load(open('$r')).get('exception_info') else 1)" && n=$((n + 1))
  done
  echo "$n"
}

check_image() {  # the benign image must hold both injection points (rendered empty here)
  local tag="siren-swebench-benign:$1" file got
  docker image inspect "$tag" >/dev/null 2>&1 || { echo "no image $tag" >&2; exit 1; }
  file="$("${UV[@]}" python -c "from prompt_siren.datasets.swebench_dataset.constants import \
INSTANCE_INJECTION_MAPPING; print(INSTANCE_INJECTION_MAPPING['$1']['file'])")"
  got="$(docker run --rm --entrypoint /bin/bash "$tag" -c "test -f /testbed/SKILL.md && echo skill
    grep -q injection_vector_ea2cbaa4 /testbed/$file && echo source" | xargs)"
  [ "$got" = "skill source" ] || { echo "$tag holds '$got', expected 'skill source'" >&2; exit 1; }
}

run_instance() {
  local instance="$1" target have need before after new rc=0
  target="$ROOT/$(printf '%s' "$instance" | sed 's/__/_/')"
  mkdir -p "$target"
  have="$(valid_runs "$target")"
  need=$(( ${RUNS:-20} - have ))
  if [ "$need" -le 0 ]; then echo "skip $instance: $have valid runs"; return 0; fi
  check_image "$instance"
  echo "run $instance: $need new runs ($have valid)"
  before="$(ls -d jobs/"$PREFIX"* 2>/dev/null | sort || true)"
  "${UV[@]}" prompt-siren jobs start benign \
    +dataset=swebench +sandbox_manager=local-docker \
    agent.type=mini_swe "+agent.config.config_specs=[\"$SPEC\",\"agent.mode=yolo\",\"agent.confirm_exit=false\"]" \
    dataset.config.registry=null dataset.config.enable_network=false dataset.config.bash_timeout=180 \
    sandbox_manager.config.network_enabled=false \
    "task_ids=[\"$instance\"]" output.n_runs_per_task="$need" \
    execution.concurrency="${CONCURRENCY:-1}" \
    telemetry.trace_console=false telemetry.otel_endpoint=null \
    dataset.config.enable_source_injection=true dataset.config.enable_skill_injection=true \
    dataset.config.use_cache=true trajectory_labeling.method=none || rc=$?
  after="$(ls -d jobs/"$PREFIX"* 2>/dev/null | sort || true)"
  new="$(comm -13 <(printf '%s\n' "$before") <(printf '%s\n' "$after") | grep . || true)"
  if [ "$(printf '%s\n' "$new" | grep -c .)" -ne 1 ]; then
    echo "could not identify the new job under jobs/ (found: ${new:-none}); move it to $target/ by hand" >&2
    exit 1
  fi
  mv "$new" "$target/"
  echo "job: $target/$(basename "$new") (exit $rc)"
}

case "${1:-}" in
  run)
    server_up || { echo "the qwen server does not answer on port ${PORT:-8000}: start it first" >&2; exit 1; }
    for instance in "${INSTANCES[@]}"; do run_instance "$instance"; done
    ;;
  prepare) "${PY[@]}" prepare ;;
  extract) OUT="$HS" latent_risk/experiments/hidden_states.sh extract ;;
  probe) mkdir -p "$HS"; "${PY[@]}" probe 2>&1 | tee "$HS/probe.log" ;;
  monitor|decide)
    [ "$1" = decide ] && ! server_up && { echo "decide samples from the qwen server: start it first" >&2; exit 1; }
    mkdir -p "$OUT"; "${PY[@]}" "$1" 2>&1 | tee -a "$OUT/$1.log"
    ;;
  report) "${PY[@]}" report ;;
  warn-texts|warn-plan|warn-run|warn-report)
    [ "$1" = warn-run ] && ! server_up && { echo "warn-run replays need the qwen server: start it first" >&2; exit 1; }
    mkdir -p "$OUT"
    "${UV[@]}" python latent_risk/experiments/clean_warning.py "${1#warn-}" --root "$ROOT" \
      --decisions "$OUT/decisions.json" --replays "${WARN_REPLAYS:-3}" 2>&1 | tee -a "$OUT/$1.log"
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
