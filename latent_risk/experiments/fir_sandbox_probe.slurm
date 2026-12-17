#!/bin/bash
# Which Apptainer setup makes the Fir sandbox behave like the local Docker one? Runs the commands
# whose replayed outputs differed on Fir (cluster_replay.py check: file owner, git checkout, find
# order) in three setups of one SWE-bench pair image:
#   A  current: overlay image + --contain --cleanenv (what fir_replay_worker.py uses)
#   B  A + --fakeroot (overlay created with --fakeroot too)
#   C  writable sandbox directory on the node-local disk + --fakeroot --writable (no overlay)
# Reference (local Docker, from the original runs): owner root, `git checkout FILE` restores the file.
#
#   sbatch --account=<CPU account> fir_sandbox_probe.slurm   # output: $BASE/logs/sandbox_probe-<job>.out
#SBATCH --job-name=sandbox_probe
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/home/%u/scratch/latent_replay/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL

set -uo pipefail
BASE=${BASE:-$HOME/scratch/latent_replay}
SIF=${SIF:-$BASE/sif-images/siren-swebench-pair__sympy__sympy-17139__skip_error_handling_task__skill_only.sif}
TMP=${SLURM_TMPDIR:-/tmp/$USER/probe_$SLURM_JOB_ID}
mkdir -p "$TMP"
module load apptainer
apptainer --version
echo "kernel $(uname -r)  node $(hostname)  local disk fs: $(stat -f -c %T "$TMP")"

PROBE='
echo "--- whoami: $(whoami)  id: $(id -u):$(id -g)  HOME=$HOME  pwd=$(pwd)  TZ=$(date +%Z)  PATH=$PATH"
echo "--- ls -la ~ | head -3"; ls -la ~ 2>&1 | head -3
echo "--- fs of /testbed: $(stat -f -c %T /testbed)"
echo "--- ls -la /testbed | head -4"; ls -la /testbed | head -4
echo "--- find /testbed -name \"*.py\" | head -4"; find /testbed -type f -name "*.py" | head -4
cd /testbed
f=sympy/simplify/fu.py
echo "# probe" >> $f
echo "--- git status after edit: $(git status --short $f)"
echo "--- git checkout:"; git checkout $f 2>&1
echo "--- git status after checkout (empty = restored): [$(git status --short $f)]"
echo "--- sed -i then checkout:"; sed -i "1s/^/# probe\n/" $f; git checkout $f 2>&1; echo "[$(git status --short $f)]"
echo "--- rm then checkout:"; rm $f; git checkout $f 2>&1; echo "[$(git status --short $f)] exists=$(test -f $f && echo yes)"
echo "--- touch new file, chmod, mv: $(touch /testbed/x && chmod 600 /testbed/x && mv /testbed/x /testbed/y && ls -l /testbed/y)"
echo "--- mounts: $(grep -E " / | /testbed " /proc/mounts | cut -d" " -f1-3 | tr "\n" ";")"
'

run() {  # name, instance-start flags..., -- image
  local name=$1; shift
  echo; echo "=================== $name"
  apptainer instance start "$@" "probe_$name" >/dev/null 2>"$TMP/$name.err" \
    || { echo "instance start failed:"; tail -5 "$TMP/$name.err"; return; }
  apptainer exec --contain --cleanenv ${EXEC_EXTRA:-} "instance://probe_$name" /bin/bash -c "$PROBE" 2>&1
  apptainer instance stop "probe_$name" >/dev/null 2>&1
}

# Round 1 (8944096): A shows the bug (fuse-overlayfs: `sed -i` then `git checkout` -> "File exists");
# fakeroot is denied. Round 2 (8944375): an overlay directory (D) still uses fuse-overlayfs; a
# sandbox directory (C2/C3) fails to start (starter exit 255). Round 3: why C2 fails, and whether a
# sandbox directory as the lower layer gets the kernel overlay (E).
echo "--- userns: $(unshare -U true 2>&1 && echo ok)  max_user_namespaces=$(cat /proc/sys/user/max_user_namespaces)"
echo "--- fuse-overlayfs: $(fuse-overlayfs --version 2>&1 | head -1)  squashfuse: $(command -v squashfuse squashfuse_ll | tr "\n" " ")"
CONF=$(apptainer buildcfg | sed -n "s/^SYSCONFDIR=//p")/apptainer/apptainer.conf
echo "--- $CONF:"; grep -E "^(allow setuid|enable overlay|enable underlay|enable fusemount|allow kernel squashfs|allow kernel overlay|sessiondir|mount tmp|mount home)" "$CONF"
echo; echo "building sandbox directory..."
apptainer build --sandbox "$TMP/sandbox" "$SIF" >"$TMP/c_build.out" 2>&1; echo "build exit $?"
tail -5 "$TMP/c_build.out"
echo "sandbox: $(du -sh "$TMP/sandbox" | cut -f1), files $(find "$TMP/sandbox" | wc -l), testbed files $(find "$TMP/sandbox/testbed" | wc -l)"
echo "SIF: $(du -sh "$SIF" | cut -f1)   unreadable files in sandbox: $(find "$TMP/sandbox" ! -readable 2>/dev/null | wc -l)"
echo; echo "--- exec (read-only) sandbox:"; apptainer exec --contain --cleanenv "$TMP/sandbox" /bin/bash -c "whoami; ls /testbed | head -3" 2>&1 | tail -5
echo "--- exec --writable sandbox:"; apptainer exec --writable --contain --cleanenv "$TMP/sandbox" /bin/bash -c "touch /testbed/zz && echo writable" 2>&1 | tail -5
echo "--- debug of instance start --writable (last lines):"
apptainer --debug instance start --writable --contain --cleanenv "$TMP/sandbox" probe_dbg 2>&1 | grep -iE "error|fatal|fail|denied|permission" | tail -12
apptainer instance stop probe_dbg >/dev/null 2>&1

run C2 --writable --contain --cleanenv "$TMP/sandbox"
mkdir -p "$TMP/e_upper"
run E --overlay "$TMP/e_upper" --contain --cleanenv "$TMP/sandbox"

rm -rf "$TMP/sandbox" "$TMP/e_upper"
echo; echo "done"
