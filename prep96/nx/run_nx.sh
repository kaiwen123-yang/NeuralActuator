#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $(uname -m) == aarch64 ]]
case "${4:-default}" in default|check-fp32) ;; *) exit 2 ;; esac
cd "$(dirname "${BASH_SOURCE[0]}")"
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_PLATFORMS=cuda JAX_PLATFORM_NAME=gpu CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/cache/nx"
export PATH="/usr/local/cuda/bin:/usr/bin:/bin"
unset XLA_FLAGS JAX_ENABLE_X64 JAX_DEFAULT_MATMUL_PRECISION PYTHONPATH PYTHONHOME
ulimit -c 0
export XLA_FLAGS="--xla_gpu_autotune_level=0"
if [[ "${4:-default}" == check-fp32 ]]; then export JAX_DEFAULT_MATMUL_PRECISION=highest; fi
exec ./venv/bin/python -I -B -u replay.py "$1" "$2" "$3" --backend gpu
