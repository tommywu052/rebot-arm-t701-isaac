#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
sdk_python="$HOME/.venvs/t701-sdk-py310/bin/python"
if [[ ! -x "$sdk_python" ]]; then
    echo 'Run scripts/setup_wsl_sdk.sh in Ubuntu-22.04 first' >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
exec "$sdk_python" -u "$project_dir/scripts/serve_sdk.py" "$@"
