#!/usr/bin/env bash
set -euo pipefail
target=${1:-}
args=(--name "${CONTAINER_NAME:-triton-$target}")
case "$target" in
  ascend)
    nodes=(/dev/davinci[0-9]* /dev/{davinci_manager,devmm_svm,hisi_hdc})
    for path in /usr/local/Ascend/driver /etc/ascend_install.info; do
      if [[ -e $path ]]; then args+=(-v "$path:$path:ro"); fi
    done
    ;;
  denglin)
    nodes=(/dev/dlgpu[0-9]* /dev/dlgpu-{ctrl,uvm,shm,dmabuf} /dev/dl-shmem /dev/dlgpu-caps/gpu*-gi*-ci*)
    ;;
  *) echo "Usage: $0 {ascend|denglin} [tritonserver options...]" >&2; exit 2 ;;
esac
shift
for dev in "${nodes[@]}"; do
  if [[ -c $dev ]]; then args+=(--device "$dev"); fi
done
repo=$(CDPATH= cd -- "${MODEL_REPOSITORY:?set MODEL_REPOSITORY to a model directory}" && pwd -P)
exec docker run -d "${args[@]}" -v "$repo:/models:ro" \
  -p "127.0.0.1:${HTTP_PORT:-18182}:8000" -p "127.0.0.1:${GRPC_PORT:-18183}:8001" \
  "${IMAGE:-local/triton-multi-accelerator:$target-dev}" "$@"
