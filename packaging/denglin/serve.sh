#!/usr/bin/env bash
set -euo pipefail
prefix=/opt/tritonserver
export SDK_DIR=${DENGLIN_SDK_ROOT:-/denglinsdk/sdk} DLI_V2=ON
export DLICC_PATH="$SDK_DIR/bin"
export LD_LIBRARY_PATH="$prefix/lib:$SDK_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$(mktemp -d /tmp/triton-XXXXXXXX)"
exec "$prefix/bin/tritonserver" --model-repository=/models --backend-directory="$prefix/backends" "$@"
