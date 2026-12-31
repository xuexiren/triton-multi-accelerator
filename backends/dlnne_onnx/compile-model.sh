#!/usr/bin/env bash
set -eo pipefail
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
helper_dir=$(cd "$(dirname "$0")" && pwd)
source "${DENGLIN_SDK_ROOT:-/denglinsdk/sdk}/env.sh" >/dev/null
export LD_LIBRARY_PATH="/opt/dl-compiler/lib:/usr/local/lib:$LD_LIBRARY_PATH"
export PATH="/dl/python/bin:$PATH"
if [[ ${4:-0} != 0 ]]; then
  exec "${DENGLIN_PYTHON:-/dl/python/bin/python3}" "$helper_dir/batch_profile.py" "$@"
fi
exec "$helper_dir/compile-dlnne" "$@"
