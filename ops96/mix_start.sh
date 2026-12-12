#!/usr/bin/env bash
# Deployment for the D54 controller already running on 12 December.
set -euo pipefail
cd "${NA_ROOT:?set the project root}"
core="$NA_ROOT/kits/fill-889d6cda102b"
tool="$NA_ROOT/kits/fill-47a6238fe113"
source "$core/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset NA96_COHORT NA96_LANE NA96_PEERS NA96_VALIDATION_PROBE NA96_S1_DIAG NA96_EXPECTED_MJX
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$tool/ops96:$core/server96" NA96_U1_EXTENSION=1 WIDE_KIT="$core"
ulimit -c 0
ref=47a6238fe113b1cebfe1950ffbbeaf82431f8d5f
test "$(git -C "$tool" rev-parse HEAD)" = "$ref"
test -z "$(git -C "$tool" status --porcelain)"
case "${1:-}" in
  check) exec taskset -c 86,87 nice -n 18 python -B -u "$tool/ops96/mix_check.py" check ;;
  run)
    python -B -c 'from common import PUBLIC,read;import sys;assert read(PUBLIC/"parallel/mixing-20261212/checks.json")["git"]==sys.argv[1]' "$ref"
    exec taskset -c 86,87 nice -n 18 python -B -u "$tool/ops96/mix_gate.py" ;;
  *) exit 2 ;;
esac
