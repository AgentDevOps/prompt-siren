#!/bin/bash
# Pack the replays of a bundle and their logs into one archive.
# Usage: bash pack_replays.sh <work_dir> <bundle_root> <name>
set -euo pipefail
W=$(readlink -f ${1:?work dir}); B=$(readlink -f ${2:?bundle root}); NAME=${3:?bundle name}
out=$W/${NAME}_returned.tar.gz
tar -czf $out -C $B truncated -C $W logs/replays_$NAME
sha256sum $out | tee $out.sha256; ls -lh $out
