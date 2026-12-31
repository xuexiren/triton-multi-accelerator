#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
python=${PYTHON:-python3}
src=${TRITON_SOURCE_DIR:-$root/src}
dest=${CLIENT_BUILD_DIR:-$root/build/client}/tritonclient
pkg=$("$python" -c 'import tritonclient.grpc; print(next(iter(tritonclient.__path__)))')
if [[ $(readlink -f "$pkg") == "$(realpath -m "$dest")" ]]; then
  echo "Unset the generated client's PYTHONPATH before regenerating it." >&2
  exit 1
fi
# The system protoc used for C++ may predate the installed Python protobuf runtime.
compiler=(protoc)
if "$python" -c 'import grpc_tools.protoc' 2>/dev/null; then
  compiler=("$python" -m grpc_tools.protoc)
fi
mkdir -p "$dest"
cp -R "$pkg/." "$dest/"
"${compiler[@]}" -I "$src/common/protobuf" --python_out="$dest/grpc" "$src/common/protobuf/model_config.proto"
PYTHONPATH="$(dirname "$dest")${PYTHONPATH:+:$PYTHONPATH}" "$python" -c 'from tritonclient.grpc import model_config_pb2'
