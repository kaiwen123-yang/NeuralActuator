#!/usr/bin/env bash
set -eu
cd "${NA_ROOT:?}"
if test -f "$(dirname "$0")/../server96/activate.sh"; then
    export S1_KIT="$(cd "$(dirname "$0")/.." && pwd)"
fi
source "${S1_KIT:-$NA_ROOT/project}/server96/activate.sh"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu MUJOCO_GL=egl
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY XLA_CLIENT_MEM_FRACTION XLA_FLAGS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="$NA_ROOT/s1-investigation/cpu-cache"
export PYTHONPATH="${S1_OVERLAY:+$S1_OVERLAY:}${S1_KIT:-$NA_ROOT/project}/server96"
ulimit -c 0
exec taskset -c "${S1_CPUS:-64-71}" nice -n 17 python -B -u "$@"
