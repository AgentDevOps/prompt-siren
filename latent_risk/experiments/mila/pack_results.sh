#!/bin/bash
# Pack the runs and their logs into one archive. Usage: bash pack_results.sh <work_dir>
set -euo pipefail
W=$(readlink -f ${1:?work dir}); cd $W
tar -czf qwen_bf16_returned.tar.gz runs logs/runs logs/vllm.log
sha256sum qwen_bf16_returned.tar.gz | tee qwen_bf16_returned.tar.gz.sha256; ls -lh qwen_bf16_returned.tar.gz
