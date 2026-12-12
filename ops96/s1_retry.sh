#!/usr/bin/env bash
# One-shot inotify worker. Only its own processes see these Python packages.
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${NA_ROOT:?Set NA_ROOT to the D54 project}"
source "$kit/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR XLA_CLIENT_MEM_FRACTION
unset NA96_COHORT NA96_LANE NA96_PEERS NA96_VALIDATION_PROBE NA96_S1_DIAG
export PYTHONPATH="$NA_ROOT/s1-investigation/versions/paper310:$kit/ops96:$kit/server96"
export JAX_COMPILATION_CACHE_DIR="$NA_ROOT/s1-investigation/retry-01/cache"
case "${1:-}" in
  check|wait) exec taskset -c 64-75 python -B -u "$kit/ops96/s1_retry.py" "$1" ;;
  *) exit 2 ;;
esac
