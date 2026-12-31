#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
prefix=${TRITON_INSTALL_PREFIX:-"${BUILD_DIR:-$root/build}/install"}
sdk=${DENGLIN_SDK_ROOT:?set DENGLIN_SDK_ROOT to the installed DLNNE SDK directory}
src="$root/backends/dlnne_onnx"
dst="$prefix/backends/dlnne_onnx"
mkdir -p "$dst"
cxx=${CXX:-g++}
"$cxx" -std=c++17 -O2 -Wall -Wextra -I "$sdk/include" "$src/compile.cc" "$src/batch_worker.cc" \
  -L "$sdk/lib" -Wl,-rpath-link,"$sdk/lib" -ldlnne -lcurt -o "$dst/compile-dlnne"
"$cxx" -std=c++17 -O2 -Wall -Wextra -shared -fPIC -I "$root/src/core/include" \
  -I "$root/third_party/picojson" -I "$sdk/include" "$src/backend.cc" \
  -L "$prefix/lib" -L "$sdk/lib" -Wl,-z,defs -ltritonserver -ldlnne -lcurt \
  -o "$dst/libtriton_dlnne_onnx.so"
install -m755 "$src/compile-model.sh" "$dst/"
install -m644 "$src/batch_profile.py" "$dst/"
