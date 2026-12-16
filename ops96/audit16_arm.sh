#!/usr/bin/env bash
# One CPU listener, exits after the two validated outcomes. No scheduling or polling.
set -eu
cd "${NA_ROOT:?set NA_ROOT}"
export NA_ROOT="$PWD";kit="$PWD/kits/fill-6a199fed86d0";core="$PWD/kits/fill-889d6cda102b";source "$core/server96/activate.sh";a="$PWD/accel14";d="$PWD/fu14";od="$PWD/o15";export PYTHONPATH="$d:$a:$PWD/mix14:$kit/ops96:$core/server96" NA96_U1_EXTENSION=1 WIDE_KIT="$core"; export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
v="$PWD/audit16"
export PYTHONPATH="$v:$PWD/eval15:$od:$PWD/s1-investigation/versions/paper310:$PWD/kits/fill-2e96da14a0a1/ops96:$core/server96:$a:$PWD/mix14:$kit/ops96"
export JAX_COMPILATION_CACHE_DIR="$v/cache"
exec taskset -c 94-97 nice -n 18 python -uB "$v/audit16_handoff.py" listen
