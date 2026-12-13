#!/usr/bin/env bash
# This launcher is bound to the six live D54 owners. No timer, no shell profiles.
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${NA_ROOT:?set the D54 root}"
core="$PWD/kits/fill-889d6cda102b"
source "$core/server96/activate.sh"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset XLA_CLIENT_MEM_FRACTION NA96_COHORT NA96_LANE NA96_EXPECTED_MJX
export PYTHONPATH="$kit/ops96:$core/server96" WIDE_KIT="$core" NA96_U1_EXTENSION=1
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "$1" in
  activate) exec taskset -c 86-87 python -B -u "$kit/ops96/w1_entry.py" activate ;;
  check|guard) exec taskset -c 86-87 nice -n 18 python -B -u "$kit/ops96/w1_entry.py" "$1" ;;
  tables) export PYTHONPATH="$kit/ops96:$kit/server96"
          exec taskset -c 88-93 nice -n 18 python -B -u "$kit/ops96/w1_tables.py" ;;
  *) exit 2 ;;
esac
