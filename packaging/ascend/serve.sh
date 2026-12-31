#!/usr/bin/env bash
set -eo pipefail
source "${CANN_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
prefix=/opt/tritonserver
export LD_LIBRARY_PATH="$prefix/lib:$prefix/backends/ascend_onnx:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
cd "$(mktemp -d /tmp/triton-XXXXXXXX)"
export ASCEND_CACHE_PATH="$PWD/ascend-cache"
mkdir -p "$ASCEND_CACHE_PATH"
exec "$prefix/bin/tritonserver" --model-repository=/models --backend-directory="$prefix/backends" "$@"
