#!/usr/bin/env bash
set -eu
cd "$NA_ROOT"
v="$PWD/audit16";core="$PWD/kits/fill-889d6cda102b"
source "$core/server96/activate.sh"
export PYTHONPATH="$v:$PWD/s1-investigation/versions/paper310:$core/server96" JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pids=()
for i in 0 1 2 3 4 5 6;do
    first=$((94+i*3))
    (export JAX_COMPILATION_CACHE_DIR="$v/cache-$i";taskset -c "$first-$((first+2))" nice -n 18 python -uB "$v/audit16_eval.py" group "$i") > "$v/cpu-$i.log" 2>&1 &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=2;done
echo "$rc" > "$v/cpu.exit"
exit "$rc"
