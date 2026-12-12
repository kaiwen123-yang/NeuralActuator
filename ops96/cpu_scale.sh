#!/usr/bin/env bash
# Invoke as bash cpu_scale.sh TAG SCRIPT from NA_ROOT. Each output is new.
set -euo pipefail
cd "${NA_ROOT:?}"
kit="$PWD/kits/fill-b3a359f68bb8"
source "$kit/server96/activate.sh"
base="$PWD/gradient-audit-20261212"
tag="$1"
[[ "$tag" =~ ^cores-[a-z0-9]+$ ]]
test -f "$2"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$NA_ROOT/s1-investigation/versions/paper310:$kit/ops96:$kit/server96"
ulimit -c 0
for n in 4 12; do
    cores=100-103
    if [ "$n" = 12 ]; then cores=92-103; fi
    d="$base/$tag-$n"
    mkdir "$d"
    export JAX_COMPILATION_CACHE_DIR="$d/cache"
    date -Is
    echo "$n CPUs"
    taskset -c "$cores" nice -n 18 python -B -u "$2" evening-more U1 "$tag-$n" >"$d/output.log" 2>&1 || { tail -n 15 "$d/output.log"; exit 1; }
    grep '^STEP' "$d/output.log"
done
date -Is
