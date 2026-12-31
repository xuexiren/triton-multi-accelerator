#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
prefix=${TRITON_INSTALL_PREFIX:-"${BUILD_DIR:-$root/build}/install"}
sdk=${CANN_ROOT:?set CANN_ROOT to the installed Ascend toolkit directory}
ort=${ASCEND_ORT_LIB_DIR:?set ASCEND_ORT_LIB_DIR to the directory containing the matching CANN-enabled ORT libraries}
dst="$prefix/backends/ascend_onnx"
mkdir -p "$dst"
proto_build=$(mktemp -d)
trap 'rm -rf "$proto_build"' EXIT
protoc -I "$root/third_party/onnx" --cpp_out="$proto_build" "$root/third_party/onnx/ascend_model.proto"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -shared -fPIC \
  -isystem "$root/src/core/include" -isystem "$root/backends/ascend_onnx/include" \
  -I "$root/third_party/picojson" -I "$sdk/include" "$root/backends/ascend_onnx/ascend_onnx.cc" \
  -I "$proto_build" "$root/backends/ascend_onnx/external_data.cc" "$proto_build/ascend_model.pb.cc" \
  -L "$ort" -L "$prefix/lib" -L "$sdk/lib64" -L "${ASCEND_DEVLIB:-$sdk/$(uname -m)-linux/devlib}" \
  -Wl,-z,defs -Wl,-rpath,'$ORIGIN' -lonnxruntime -ltritonserver -lascend_hal -lascendcl -lprotobuf \
  -o "$dst/libtriton_ascend_onnx.so"
cp -a "$ort"/libonnxruntime*.so* "$dst/"
