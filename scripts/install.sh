#!/usr/bin/env bash
# Install only the requested role in its own venv. Does not modify system Python.
set -eu -o pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  engine|gateway|platform) role="$1";;
  *) echo 'Usage: scripts/install.sh platform|gateway|engine' >&2; exit 2;;
esac
umask 077
venv=".venv-$role"
if [[ "$role" = engine && "$(uname -sm)" != "Linux x86_64" ]]; then
    echo 'This engine profile targets Linux x86_64 with NVIDIA GPUs.' >&2; exit 2
fi
mkdir -p .cache
export UV_CACHE_DIR="$PWD/.cache/uv" PIP_CACHE_DIR="$PWD/.cache/pip"
args=(-r "requirements/$role.txt")
if [[ -f "requirements/$role.lock" && ( "$role" = platform || "$role" = engine || "$(uname -sm)" = "Darwin arm64" ) ]]; then
    args+=(-c "requirements/$role.lock")
fi
if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$venv/bin/python" ]]; then
        uv venv --python "${PYTHON:-3.12}" "$venv"
    fi
    UV_LINK_MODE=hardlink uv pip install --python "$venv/bin/python" "${args[@]}"
    uv pip check --python "$venv/bin/python"
else
    python_bin="${PYTHON:-python3.12}"
    if [[ -z "${PYTHON:-}" ]] && ! command -v "$python_bin" >/dev/null 2>&1; then
        for python_path in "$HOME"/.local/share/uv/python/cpython-3.12-*/bin/python3; do
            if [[ -x "$python_path" ]]; then python_bin="$python_path"; break; fi
        done
    fi
    if [[ ! -x "$venv/bin/python" ]]; then
        "$python_bin" -m venv "$venv"
    fi
    "$venv/bin/python" -m pip install "${args[@]}"
    "$venv/bin/python" -m pip check
fi
