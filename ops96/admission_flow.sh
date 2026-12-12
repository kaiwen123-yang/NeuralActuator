#!/usr/bin/env bash
# D54 only. Dispatch and training stay with their original parent processes.
set -euo pipefail
cd "${NA_ROOT:?}"
tool="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
core="$NA_ROOT/kits/fill-889d6cda102b"
source "$core/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset XLA_PYTHON_CLIENT_ALLOCATOR XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_MEM_FRACTION
unset NA96_COHORT NA96_LANE NA96_PEERS NA96_VALIDATION_PROBE NA96_S1_DIAG NA96_EXPECTED_MJX
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$tool/ops96:$core/server96" NA96_U1_EXTENSION=1 WIDE_KIT="$core"
ulimit -c 0
case "${1:-}" in
  check) script=test_admission_flow ;;
  replay) script=flow_replay ;;
  activate) script=activate_flow ;;
  *) exit 2 ;;
esac
exec taskset -c 86,87 nice -n 18 python -B -u "$tool/ops96/$script.py"
