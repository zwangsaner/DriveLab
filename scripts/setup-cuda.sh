#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
project_root="$PWD"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export MAX_JOBS="${MAX_JOBS:-4}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$project_root/.deps/uv-cache}"

if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    printf 'Set CUDA_HOME to the CUDA 12.8 Toolkit directory.\n' >&2
    exit 1
fi

uv sync --locked --system-certs
