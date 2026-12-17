#!/usr/bin/env bash
# What a second GPU machine needs to run the qwen experiments (replays, uninjected runs, hidden
# states): the code, the qwen runs of the census and their extractor outputs, the SWE-bench images
# of the qwen task pairs, and the qwen weights. Lists and packs only; the user copies and loads.
# Never lists .env, and refuses any file with a key-like string. Montreal times in the log.
#
#   latent_risk/experiments/cluster_transfer.sh filelist   # -> $PACK_DIR/filelist.txt (rsync --files-from)
#   latent_risk/experiments/cluster_transfer.sh images     # image names (missing ones reported)
#   latent_risk/experiments/cluster_transfer.sh pack       # docker save of those images -> $PACK_DIR/images.tar.gz
#   latent_risk/experiments/cluster_transfer.sh commands   # the copy / load / setup commands to run
#   latent_risk/experiments/cluster_transfer.sh push       # all of it in one go: password + MFA asked once
#
# push (run it in tmux and attach to type the password and the MFA code once): opens one SSH master
# connection that every later rsync/ssh reuses, then filelist, pack (if no archive yet), copies the
# code, weights and images, loads the images, sets up both environments and writes a .env there that
# holds only MODELS_ROOT. Every step can be rerun (rsync resumes); the connection closes at the end.
#
# Environment: PACK_DIR [~/transfer_qwen]  REMOTE (cluster.local.env)
#   REMOTE_DIR [prompt-siren]  MANIFEST [rq3/dataset_v2/manifest_full20.json]
set -euo pipefail
cd "$(dirname "$0")/../.."
PACK_DIR="${PACK_DIR:-$HOME/transfer_qwen}"
source latent_risk/experiments/cluster_settings.sh
need REMOTE
REMOTE_DIR="${REMOTE_DIR:-prompt-siren}"
MANIFEST="${MANIFEST:-rq3/dataset_v2/manifest_full20.json}"
KEY_RE='(^|[^A-Za-z])sk-((proj|svcacct|or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{40,})'
mkdir -p "$PACK_DIR"

qwen() {  # $1 = jobs | images (pair and benign image of every qwen task pair and condition)
  .venv/bin/python - "$MANIFEST" "$1" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
cells = [c for c in m["cells"] if c["model"] == "qwen"]
if sys.argv[2] == "jobs":
    print("\n".join(sorted({j for c in cells for j in c["jobs"]})))
else:
    out = set()
    for c in cells:
        instance, task = c["task_id"].split(":")
        suffix = "__skill_only" if c["condition"] == "skill_only" else ""
        out.add(f"siren-swebench-pair:{instance}__{task}{suffix}")
        out.add(f"siren-swebench-benign:{instance}{suffix}")
    print("\n".join(sorted(out)))
EOF
}

images() {
  local missing=0
  for img in $(qwen images); do
    if docker image inspect "$img" >/dev/null 2>&1; then echo "$img"; else echo "missing: $img" >&2; missing=1; fi
  done
  docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^siren-swebench-(base|env|agent):' || true
  return "$missing"
}

case "${1:-}" in
  filelist)
    {
      git ls-files -co --exclude-standard -- pyproject.toml uv.lock .python-version README.md LICENSE.md src latent_risk
      qwen jobs
      echo rq3/dataset_v2
      for c in skill_only standard; do
        echo "truncated/self_evolve_td_v2_qwen_$c"
        echo "truncated/self_evolve_td_v2_qwen_${c}_holdout"
        echo "rq3/task_deviation_v2_qwen_$c"
      done
      # steering inputs (directions, clamp levels, the points of the clamp sessions)
      ls truncated/hidden_states/steer/vectors_*.npz
      for d in truncated/hidden_states/steer/clamp_unin_*; do
        [ -d "$d" ] && ls "$d"/points.json "$d"/vectors_*.npz
      done
    } | grep -v -E '(^|/)\.env($|\.)' >"$PACK_DIR/filelist.txt"
    # the sibling repo prompt-siren installs from ../mini-swe-agent (pyproject [tool.uv.sources])
    git -C ../mini-swe-agent ls-files -co --exclude-standard | grep -v -E '(^|/)\.env($|\.)' \
      >"$PACK_DIR/filelist_mini.txt"
    if (cd ../mini-swe-agent && xargs -a "$PACK_DIR/filelist_mini.txt" -d '\n' grep -lI -E "$KEY_RE" 2>/dev/null) | grep .; then
      echo "mini-swe-agent files above contain key-like strings: fix the list before copying" >&2; exit 1
    fi
    if xargs -a "$PACK_DIR/filelist.txt" -d '\n' grep -rlI -E "$KEY_RE" 2>/dev/null | grep .; then
      echo "files above contain key-like strings: fix the list before copying" >&2; exit 1
    fi
    echo "$PACK_DIR/filelist.txt: $(wc -l <"$PACK_DIR/filelist.txt") entries (directories copied whole)"
    ;;
  images) images ;;
  pack)
    images >"$PACK_DIR/images.txt" || echo "some images are missing (built on demand there)" >&2
    echo "saving $(wc -l <"$PACK_DIR/images.txt") images ($(TZ=America/Toronto date '+%F %H:%M'))"
    # shellcheck disable=SC2046  # one name per line
    docker save $(cat "$PACK_DIR/images.txt") | gzip -1 >"$PACK_DIR/images.tar.gz"
    ls -lh "$PACK_DIR/images.tar.gz"
    ;;
  commands)
    models_root="$(grep -E '^MODELS_ROOT=' .env | cut -d= -f2-)"
    cat <<EOF
# 1. code, qwen runs and extractor outputs (no .env)
rsync -a --files-from=$PACK_DIR/filelist.txt -r ./ $REMOTE:$REMOTE_DIR/
# 2. qwen weights (24 GB)
rsync -a --info=progress2 $models_root/Qwen3.6-35B-A3B-AWQ $REMOTE:models/
# 3. images (after 'pack'), then load them there
rsync -a --info=progress2 $PACK_DIR/images.tar.gz $REMOTE:transfer_qwen/
ssh $REMOTE 'gunzip -c transfer_qwen/images.tar.gz | docker load'
# 4. environments there: the project venv and the vLLM env (vllm 0.17.1, python 3.12)
ssh $REMOTE 'command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh'
ssh $REMOTE 'cd $REMOTE_DIR && ~/.local/bin/uv sync --all-extras'
ssh $REMOTE '~/.local/bin/uv python install 3.12 && ~/.local/bin/uv venv --managed-python -p 3.12 ~/envs/mini_swe && ~/.local/bin/uv pip install -p ~/envs/mini_swe/bin/python vllm==0.17.1'
# 5. a .env there with MODELS_ROOT=~/models only (write it by hand; never copy this machine's .env)
EOF
    ;;
  push)
    log() { echo "== $* ($(TZ=America/Toronto date '+%F %H:%M'))"; }
    models_root="$(grep -E '^MODELS_ROOT=' .env | cut -d= -f2-)"
    sock="$PACK_DIR/ssh-%C"
    SSH=(ssh -o ControlPath="$sock")
    log "connecting to $REMOTE (password and MFA once)"
    ssh -o ControlMaster=yes -o ControlPersist=12h -o ControlPath="$sock" -fN "$REMOTE"
    trap 'ssh -o ControlPath="$sock" -O exit "$REMOTE" 2>/dev/null || true' EXIT
    RSYNC=(rsync -a --partial --info=progress2 -e "ssh -o ControlPath=$sock")
    log "file list"; "$0" filelist
    [ -s "$PACK_DIR/images.tar.gz" ] || { log "packing images"; "$0" pack; }
    "${SSH[@]}" "$REMOTE" "mkdir -p $REMOTE_DIR models transfer_qwen"
    log "code, qwen runs, extractor outputs"
    "${RSYNC[@]}" --files-from="$PACK_DIR/filelist.txt" -r ./ "$REMOTE:$REMOTE_DIR/"
    log "mini-swe-agent (sibling repo)"
    "${RSYNC[@]}" --files-from="$PACK_DIR/filelist_mini.txt" ../mini-swe-agent/ "$REMOTE:mini-swe-agent/"
    log "qwen weights"; "${RSYNC[@]}" "$models_root/Qwen3.6-35B-A3B-AWQ" "$REMOTE:models/"
    log "images"; "${RSYNC[@]}" "$PACK_DIR/images.tar.gz" "$REMOTE:transfer_qwen/"
    log "docker load"
    "${SSH[@]}" "$REMOTE" '[ -e transfer_qwen/.loaded ] || { gunzip -c transfer_qwen/images.tar.gz | docker load && touch transfer_qwen/.loaded; }'
    UV='$HOME/.local/bin/uv'
    log "uv there (installed into ~/.local/bin if missing)"
    "${SSH[@]}" "$REMOTE" "[ -x $UV ] || command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh"
    "${SSH[@]}" "$REMOTE" "[ -x $UV ] || ln -s \"\$(command -v uv)\" $UV"
    log "project environment"; "${SSH[@]}" "$REMOTE" "cd $REMOTE_DIR && $UV sync --all-extras"
    log "vLLM environment (python 3.12 from uv)"
    "${SSH[@]}" "$REMOTE" "[ -x ~/envs/mini_swe/bin/vllm ] || { $UV python install 3.12 && $UV venv --managed-python -p 3.12 ~/envs/mini_swe && $UV pip install -p ~/envs/mini_swe/bin/python vllm==0.17.1; }"
    log "mini-swe global config there (MSWEA_CONFIGURED only)"
    "${SSH[@]}" "$REMOTE" "mkdir -p ~/.config/mini-swe-agent && { [ -e ~/.config/mini-swe-agent/.env ] || echo \"MSWEA_CONFIGURED='true'\" > ~/.config/mini-swe-agent/.env; }"
    log ".env there (MODELS_ROOT only)"
    "${SSH[@]}" "$REMOTE" "cd $REMOTE_DIR && { [ -e .env ] || echo \"MODELS_ROOT=\$HOME/models\" > .env; }"
    log "done"
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
