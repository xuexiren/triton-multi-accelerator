#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${BUILD_DIR:-"$root/build"}
prefix=${TRITON_INSTALL_PREFIX:-"$out/install"}
if [[ -n ${BUILD_DEPS_PREFIX:-} ]]; then
  tools=$BUILD_DEPS_PREFIX
  export PATH="$tools/bin:$PATH" CMAKE_PREFIX_PATH="$tools:${CMAKE_PREFIX_PATH:-}"
  export CPLUS_INCLUDE_PATH="$tools/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  export LIBRARY_PATH="$tools/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$tools/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PKG_CONFIG_PATH="$tools/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
fi
build="$out/triton-server"
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DTRITON_EMBED_PYTHON="${TRITON_EMBED_PYTHON:-OFF}"
cmake --build "$build" --target tritonserver --parallel "${JOBS:-4}"
install -Dm755 "$build/tritonserver" "$prefix/bin/tritonserver"
install -Dm755 "$build/core/libtritonserver.so" "$prefix/lib/libtritonserver.so"
install -Dm755 "$build/libtriton-model-proto.so" "$prefix/lib/libtriton-model-proto.so"
