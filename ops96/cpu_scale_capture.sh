#!/usr/bin/env bash
# Private CPU-only recheck of the recorded cores-p1a evidence.
set -euo pipefail
cd "${NA_ROOT:?}"
source "$PWD/kits/fill-b3a359f68bb8/server96/activate.sh"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runpy(){ taskset -c 86,87 nice -n 18 python -B "$@"; }
root="$PWD/gradient-audit-20261212"
fixed="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
kit="$PWD/kits/fill-b3a359f68bb8"
export PYTHONPATH="$PWD/s1-investigation/versions/paper310:$kit/ops96:$kit/server96"
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for n in 4 12; do
   cores=100-103
   if [ "$n" = 12 ]; then cores=92-103; fi
   d="$root/cores-recheck-$n"
   mkdir "$d"
   cp -r "$root/cores-p1a-$n/cache" "$d/cache"
   export JAX_COMPILATION_CACHE_DIR="$d/cache"
   taskset -c "$cores" nice -n 18 python -B -u "$fixed/cpu_scale_capture.py" evening-more U1 "cores-recheck-$n" >"$d/output.log" 2>&1 || { tail -n 12 "$d/output.log"; exit 1; }
   tail -n 1 "$d/output.log"
done
runpy "$fixed/cpu_scale_delta.py"
