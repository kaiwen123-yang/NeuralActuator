#!/usr/bin/env bash
# Run from the D54 workspace. Isolate both companions from CUDA and MPS.
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${NA_ROOT:?set the project root}"
source "$kit/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_PREALLOCATE JAX_COMPILATION_CACHE_DIR
unset NA96_COHORT NA96_LANE NA96_U1_EXTENSION NA96_EXPECTED_MJX
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$kit/ops96:$kit/server96"
ulimit -c 0
case "${1:-}" in
    cache) exec taskset -c 85 nice -n 18 python -B -u "$kit/ops96/cpu_cache.py" "$2" ;;
    tables) exec taskset -c 88-93 nice -n 18 python -B -u "$kit/ops96/cpu_reports.py" "$2" ;;
    *) exit 2 ;;
esac
