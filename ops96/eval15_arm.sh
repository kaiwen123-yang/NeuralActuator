#!/usr/bin/env bash
# One-shot CPU receipt listener. No timer, no job submission and no GPU access.
set -eu
: "${NA_ROOT:?set NA_ROOT to the D54 project root}"
cd "$NA_ROOT"
core="$PWD/kits/fill-889d6cda102b"
kit="$PWD/kits/fill-6a199fed86d0"
od="$PWD/o15"
v="$PWD/eval15"
a="$PWD/accel14"
source "$core/server96/activate.sh"
export NA96_U1_EXTENSION=1 WIDE_KIT="$core"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$od:$PWD/s1-investigation/versions/paper310:$PWD/kits/fill-2e96da14a0a1/ops96:$core/server96:$a:$PWD/mix14:$kit/ops96";export PYTHONUNBUFFERED=1 JAX_COMPILATION_CACHE_DIR="$od/cpu-cache";export PYTHONPATH="$v:$PYTHONPATH";export JAX_COMPILATION_CACHE_DIR="$v/checks";
exec taskset -c 94-97 nice -n 18 "$PWD/py310/bin/python" -B -u "$v/eval15_route.py" handoff
