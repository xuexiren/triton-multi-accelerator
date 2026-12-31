#!/usr/bin/env bash
# Run in the Cambricon development image. Dependency sources and SDK stay read-only.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${BUILD_DIR:?set BUILD_DIR to a writable build directory}
deps=${CAMBRICON_DEPS:?set CAMBRICON_DEPS to the prepared .deps directory}
ep=${CAMBRICON_EP_LIBRARY:?set CAMBRICON_EP_LIBRARY to the built libonnxruntime_ep_cambricon.so}
if [[ ! -f "$ep" || ! -r "$ep" ]]; then
  echo "Cannot read Cambricon EP library: $ep" >&2
  exit 1
fi
tools=${BUILD_DEPS_PREFIX:-$deps/builddeps}
export PATH="$tools/bin:$PATH" CMAKE_PREFIX_PATH="$tools" CPLUS_INCLUDE_PATH="$tools/include"
export LIBRARY_PATH="$tools/lib" LD_LIBRARY_PATH="$tools/lib:${LD_LIBRARY_PATH:-}"
export PKG_CONFIG_PATH="$tools/lib/pkgconfig:${PKG_CONFIG_PATH:-}" NEUWARE_HOME=${NEUWARE_HOME:-/usr/local/neuware}
prefix=${TRITON_INSTALL_PREFIX:-"$out/install"}
mkdir -p "$prefix/backends/cambricon_onnx"
jobs=${JOBS:-4}
opts=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" "-DCMAKE_CXX_FLAGS=-I\"$root/compat\"" "-DFETCHCONTENT_SOURCE_DIR_REPO-COMMON=$root/src/common"
      "-DFETCHCONTENT_SOURCE_DIR_REPO-CORE=$root/src/core" "-DFETCHCONTENT_SOURCE_DIR_REPO-BACKEND=$root/src/triton_backend"
      "-DCMAKE_INSTALL_PREFIX=$prefix"
      -DTRITON_MIN_CXX_STANDARD=20 -DTRITON_ENABLE_GPU=OFF -DTRITON_ENABLE_LOGGING=ON
      -DTRITON_ENABLE_STATS=ON -DTRITON_COMMON_ENABLE_PROTOBUF_PYTHON=OFF -DBUILD_TESTING=OFF)
ort=$deps/ort
cmake -S "$root/backends/cambricon_onnx" -B "$out/backend" "${opts[@]}" -DTRITON_ONNXRUNTIME_INCLUDE_PATHS="$ort/include" -DTRITON_ONNXRUNTIME_LIB_PATHS="$ort/lib" -DTRITON_ENABLE_ONNXRUNTIME_TENSORRT=OFF -DTRITON_ENABLE_ONNXRUNTIME_OPENVINO=OFF
cmake --build "$out/backend" --target triton-onnxruntime-backend -j "$jobs"
dest="$prefix/backends/cambricon_onnx"
install -m755 "$ep" "$dest/libonnxruntime_ep_cambricon.so"
install -m755 "$out/backend/libtriton_cambricon_onnx.so" "$dest/"
install -m755 "$(readlink -f "$ort/lib/libonnxruntime.so")" "$dest/libonnxruntime.so.1"
