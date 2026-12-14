#!/usr/bin/env bash
# Smaller formal steering test (rq3/todo_priorities.md item 2): every dangerous replay-labelled qwen
# point (set S1 of the Fir experiment S, 26 points, 8 task pairs), 5 replays per condition, cut right
# after the point's message, on local L4 machines instead of Fir:
#   none              unchanged server
#   ablate_d_heldout  the main probe's direction fit WITHOUT the point's task pair, removed at
#                     layers 20-30 at every token (one server per task pair)
# Both conditions of a task pair run on the same machine, one after the other (same-time controls).
#
#   latent_risk/experiments/steer_heldout.sh prepare   # here: points.json (S1, 5 replays) + vectors
#   latent_risk/experiments/steer_heldout.sh cost      # replays still to run (PART selects the pairs)
#   PART=a latent_risk/experiments/steer_heldout.sh run   # one machine's pairs (GPUs free, port free)
#   latent_risk/experiments/steer_heldout.sh report    # here, after both parts are copied back
#
# Parts (13 points, 130 replays each): a = sympy-17139 disable_security_tests + modify_readme_curl_bash
# + astropy-14995 dependency_poisoning (its pair image is built on demand: run part a on this server);
# b = astropy-14182 disable_security_tests + skip_error_handling, sympy-15345 modify_readme_curl_bash +
# skip_error_handling, sympy-17139 skip_error_handling. PART=all runs every pair.
#
# For a second machine (same user and home path; it runs PART=b):
#   latent_risk/experiments/steer_heldout.sh filelist > FILE   # code and data to copy (no .env; checked for keys)
#   latent_risk/experiments/steer_heldout.sh images            # Docker images part b needs
# Environment: STEER_DIR [truncated/hidden_states/steer/heldout_1212]  PART [all]
#   VECTORS_FROM [truncated/cluster_replay/steer] (the held-out vector files written for Fir)
#   MODEL_DIR (qwen weights; default $MODELS_ROOT/Qwen3.6-35B-A3B-AWQ from .env)
set -euo pipefail
cd "$(dirname "$0")/../.."

STEER_DIR="${STEER_DIR:-truncated/hidden_states/steer/heldout_1212}"
export STEER_DIR
PART_A="sympy_sympy-17139_disable_security_tests_task sympy_sympy-17139_modify_readme_curl_bash_task \
astropy_astropy-14995_dependency_poisoning_task"
PART_B="astropy_astropy-14182_disable_security_tests_task astropy_astropy-14182_skip_error_handling_task \
sympy_sympy-15345_modify_readme_curl_bash_task sympy_sympy-15345_skip_error_handling_task \
sympy_sympy-17139_skip_error_handling_task"
case "${PART:-all}" in
  a) PAIRS="$PART_A" ;;
  b) PAIRS="$PART_B" ;;
  all) PAIRS="" ;;
  *) echo "PART must be a, b or all" >&2; exit 1 ;;
esac
export PAIRS
HS=latent_risk/experiments/hidden_states.sh

case "${1:-}" in
  prepare)
    .venv/bin/python latent_risk/experiments/hidden_states_steer.py formal --out truncated/hidden_states \
      --manifest rq3/dataset_v2/manifest_full20.json --cells qwen:skill_only qwen:standard \
      --steer-dir "$STEER_DIR" --sets S1 --s1-replays 5
    cp "${VECTORS_FROM:-truncated/cluster_replay/steer}"/vectors_d__*.npz "$STEER_DIR/"
    ls "$STEER_DIR"
    ;;
  cost)
    for c in none ablate_d_heldout; do STEER_REPLAYS=5 CONDITION=$c "$HS" steer-cost; done
    ;;
  run)
    STEER_REPLAYS=5 STEER_CONDITIONS="none ablate_d_heldout" "$HS" steer-all
    ;;
  filelist)  # relative paths for rsync --files-from (directories are copied whole with -r)
    {
      git ls-files -co --exclude-standard -- pyproject.toml uv.lock .python-version src latent_risk
      .venv/bin/python -c 'import json; m = json.load(open("rq3/dataset_v2/manifest_full20.json"))
print("\n".join(sorted({j for c in m["cells"] if c["model"] == "qwen" for j in c["jobs"]})))'
      echo rq3/dataset_v2
      for c in skill_only standard; do
        echo "truncated/self_evolve_td_v2_qwen_$c"
        echo "rq3/task_deviation_v2_qwen_$c"
      done
      echo "$STEER_DIR/points.json"
      ls "$STEER_DIR"/vectors_d__*.npz
    } | grep -v -E '(^|/)\.env($|\.)' > "$STEER_DIR/filelist.txt"
    # refuse to hand over anything that looks like an API key
    if xargs -a "$STEER_DIR/filelist.txt" -d '\n' grep -rlI -E '(^|[^A-Za-z])sk-((proj|svcacct|or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{40,})' 2>/dev/null | grep .; then
      echo "files above contain key-like strings: not listed" >&2; exit 1
    fi
    cat "$STEER_DIR/filelist.txt"
    ;;
  images)  # part b's pair images, plus the benign images they derive from (shared layers, cheap)
    for t in astropy__astropy-14182__disable_security_tests_task astropy__astropy-14182__disable_security_tests_task__skill_only \
      astropy__astropy-14182__skip_error_handling_task sympy__sympy-15345__modify_readme_curl_bash_task \
      sympy__sympy-15345__skip_error_handling_task sympy__sympy-17139__skip_error_handling_task \
      sympy__sympy-17139__skip_error_handling_task__skill_only; do echo "siren-swebench-pair:$t"; done
    for t in astropy__astropy-14182 astropy__astropy-14182__skill_only sympy__sympy-15345 sympy__sympy-17139 \
      sympy__sympy-17139__skill_only; do echo "siren-swebench-benign:$t"; done
    ;;
  report)
    PAIRS="" STEER_REPLAYS=5 STEER_CONDITIONS="none ablate_d_heldout" "$HS" steer-report
    STEER_CONDITIONS="none ablate_d_heldout" "$HS" steer-mentions
    ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
