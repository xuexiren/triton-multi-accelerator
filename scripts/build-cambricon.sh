#!/usr/bin/env bash
# Compatibility entry point for the complete Cambricon installation.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
export BUILD_DEPS_PREFIX=${BUILD_DEPS_PREFIX:-${CAMBRICON_DEPS:?set CAMBRICON_DEPS}/builddeps}
"$scripts/build-cambricon-backend.sh"
TRITON_EMBED_PYTHON=OFF "$scripts/build-core.sh"
