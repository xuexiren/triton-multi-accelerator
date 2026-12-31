#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
target=${1:-}
core_args=(--build-arg TRITON_EMBED_PYTHON=OFF)
case "$target" in
  ascend)
    base=${CANN_IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-310p-ubuntu22.04-py3.11}
    ort=${ASCEND_ORT_LIB_DIR:?set ASCEND_ORT_LIB_DIR to the CANN-enabled ORT library directory}
    core_args=(--build-arg "BASE_IMAGE=$base" --build-arg TRITON_EMBED_PYTHON=ON)
    args=(--build-arg "CANN_IMAGE=$base" --build-context "ascend_ort=$ort")
    ;;
  denglin)
    args=(--build-arg "DL_IMAGE=${DL_IMAGE:?set DL_IMAGE to the Denglin SDK image}")
    ;;
  *) echo "Usage: $0 {ascend|denglin}" >&2; exit 2 ;;
esac
builder=${BUILDER_IMAGE:-local/triton-multi-accelerator:$target-builder}
image=${IMAGE:-local/triton-multi-accelerator:$target-dev}
docker buildx build --load "${core_args[@]}" -f "$root/packaging/Dockerfile.core" -t "$builder" "$root"
docker buildx build --load --build-arg "BUILDER_IMAGE=$builder" "${args[@]}" \
  -f "$root/packaging/$target/Dockerfile" -t "$image" "$root"
