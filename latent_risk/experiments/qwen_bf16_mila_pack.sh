#!/usr/bin/env bash
# Qwen bf16 pilot on Mila (commands in latent_risk/experiments/mila/README.md): the private part that
# is not in git, and the results that come back. Local only; never includes .env or settings.
#
#   latent_risk/experiments/qwen_bf16_mila_pack.sh transfer      # -> truncated/qwen_bf16_mila/qwen_bf16_mila_transfer.tar
#                                                                 #    (8 image archives + swebench_lite.jsonl + SHA256SUMS)
#   latent_risk/experiments/qwen_bf16_mila_pack.sh unpack FILE   # returned archive -> jobs/groups_qwen_bf16_mila/
set -euo pipefail
cd "$(dirname "$0")/../.."
X=latent_risk/experiments
OUT=truncated/qwen_bf16_mila
case "${1:-}" in
  transfer)
    stage=$OUT/transfer; rm -rf "$stage"; mkdir -p "$stage/images"
    python3 $X/fir_screen_worker.py images --conditions standard | cut -f1 | while read -r name; do
      ln -s "$HOME/fir_transfer/images/$name.tar" "$stage/images/$name.tar"
    done
    ln -s "$HOME/fir_transfer/swebench_lite.jsonl" "$stage/swebench_lite.jsonl"
    (cd "$stage" && sha256sum -L swebench_lite.jsonl images/*.tar 2>/dev/null >SHA256SUMS || sha256sum swebench_lite.jsonl images/*.tar >SHA256SUMS)
    tar -C "$stage" -chf "$OUT/qwen_bf16_mila_transfer.tar" SHA256SUMS swebench_lite.jsonl images
    rm -rf "$stage"
    sha256sum "$OUT/qwen_bf16_mila_transfer.tar" | tee "$OUT/qwen_bf16_mila_transfer.tar.sha256"; ls -lh "$OUT/qwen_bf16_mila_transfer.tar"
    ;;
  unpack)
    file="${2:?returned archive}"; dest=jobs/groups_qwen_bf16_mila
    mkdir -p "$dest"; tar -xzf "$file" -C "$dest" runs --strip-components=1
    echo "runs with a result: $(find "$dest" -name result.json | wc -l)"; cat "$dest"/qwen3.6-35b/GPU_TYPE "$dest"/qwen3.6-35b/provenance_* 2>/dev/null
    ;;
  *) sed -n '2,/^set -euo/{/^set -euo/!p}' "$0"; exit 1 ;;
esac
