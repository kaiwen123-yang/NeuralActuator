#!/usr/bin/env bash
# File processing and in-session personal 5080 training only.
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
export REPO="$(dirname "$PWD")"
export D0="$(dirname "$REPO")"
export PHROOT="$D0/private02"
export NR="$HOME/research/NA-runs"
export PHUP="${PHUP:-$NR/NA-R1-fs5CvLBA/upstream/NeuralActuator}"
export PHDS="${1:?Specify the local v2 dataset}"
shift
export PYTHONPATH="$PWD:$REPO/native:$PHUP:$NR/tools/post"
export JAX_COMPILATION_CACHE_DIR="$NR/piper5080-cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.52 CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl LP_NUM_THREADS=3 MPLCONFIGDIR="$PHROOT/mpl"
P="$NR/.na-py310/bin/python"
test -f "$PHDS/manifest.jsonl"
case "$1" in
  data) exec "$P" -Bu recordings.py ;;
  oracle) export JAX_PLATFORMS=cpu; exec "$P" -Bu crosscheck_ranges.py ;;
  quiet) shift; export JAX_PLATFORMS=cpu; exec nice -n 15 "$P" -Bu quiet.py "$@" ;;
  ranges) exec "$P" -Bu range_check.py ;;
  check) export JAX_PLATFORMS=cpu; exec "$P" -Bu verify_physics.py ;;
  preflight) exec "$P" -Bu engine.py ;;
  train) shift; exec "$P" -Bu train.py "$@" ;;
  baseline) exec "$P" -Bu baselines.py ;;
  controls) export XLA_PYTHON_CLIENT_MEM_FRACTION=0.09; exec "$P" -Bu mjx_controls.py --gpu-control ;;
  rescore) shift; export JAX_PLATFORMS=cpu; exec nice -n 12 "$P" -Bu rescore.py "$@" ;;
  aligned) shift; exec nice -n 12 "$P" -Bu aligned.py "$@" ;;
  compare) shift; exec nice -n 14 "$P" -Bu compare_movie.py "$@" ;;
  prefix) shift; exec nice -n 10 "$P" -Bu prefix_eval.py "$@" ;;
  snapshot) shift; exec nice -n 10 "$P" -Bu snapshot.py "$@" ;;
  render) shift; exec nice -n 14 "$P" -Bu render.py "$@" ;;
  dashboard) shift; exec nice -n 12 "$P" -Bu dashboard.py "$@" ;;
  *) echo 'Unknown action' >&2; exit 2 ;;
esac
