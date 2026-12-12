#!/usr/bin/env bash
# Workstation WSL2. Use an empty output folder and an existing pinned R1 installation.
set -euo pipefail
umask 077
code="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${1:?new work folder containing no bundle01 or results}"
data="${2:?NA-runs directory}"
python="$data/.na-py310/bin/python"
src="$data/NA-R1-fs5CvLBA/upstream/NeuralActuator"
refs="$data/measured-21-20261210-2203"
test ! -e bundle01 && test ! -e results || exit 3
mkdir results logs cache tmp
unset PYTHONHOME PYTHONPATH XLA_FLAGS JAX_ENABLE_X64 JAX_DEFAULT_MATMUL_PRECISION
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME="$PWD/cache"
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/cache/mpl" JAX_COMPILATION_CACHE_DIR="$PWD/cache/pc-jax"
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
"$python" -I -B "$code/pack.py" "$src" "$refs" bundle01 >logs/package.log 2>&1
sha=$(sha256sum bundle01/manifest.json | cut -d' ' -f1)
echo "Check the exact manifest digest before transfer: $sha"
"$python" -I -B "$code/replay.py" bundle01 "$sha" results/pc01 --backend cpu >logs/pc01.log 2>&1
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda JAX_PLATFORM_NAME=gpu
"$python" -I -B "$code/replay.py" bundle01 "$sha" results/gpu01 --backend gpu >logs/gpu01.log 2>&1
export JAX_DEFAULT_MATMUL_PRECISION=highest
"$python" -I -B "$code/replay.py" bundle01 "$sha" results/gpu02 --backend gpu >logs/gpu02.log 2>&1
