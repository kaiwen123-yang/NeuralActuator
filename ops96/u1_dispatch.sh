#!/usr/bin/env bash
# U1 extension. Keep the incumbent P1 execution base and its parent unchanged.
set -euo pipefail
cd "${NA_ROOT:?set the project root}"
ext="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
core="$NA_ROOT/kits/fill-889d6cda102b"
source "$core/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR
unset NA96_COHORT NA96_LANE NA96_PEERS NA96_VALIDATION_PROBE NA96_S1_DIAG NA96_EXPECTED_MJX
export PYTHONPATH="$ext/ops96:$core/server96" NA96_U1_EXTENSION=1 WIDE_KIT="$core"
ulimit -c 0
case "${1:-}" in
    check|wait) exec taskset -c 22,23 python -B -u "$ext/ops96/u1_dispatch.py" "$1" ;;
    *) exit 2 ;;
esac
