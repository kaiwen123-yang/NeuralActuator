#!/usr/bin/env bash
# Linux file events and process exits only. No clock or recurring task.
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${NA_ROOT:?D54 project root}"
source "$kit/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR
unset NA96_COHORT NA96_LANE NA96_PEERS NA96_VALIDATION_PROBE NA96_S1_DIAG
export PYTHONPATH="$kit/ops96:$kit/server96" WIDE_KIT="$kit"
case "${1:-}" in
    check|takeover) exec taskset -c 22,23 python -B -u "$kit/ops96/fill_dispatch.py" "$1" ;;
    *) exit 2 ;;
esac
