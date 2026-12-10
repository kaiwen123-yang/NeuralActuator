#!/usr/bin/env bash
# WSL2 launcher. Does not install system software or access a robot.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${NA_RUNS_DIR:-$HOME/research/NA-runs}"
MODE="${1:-all}"
GPU="${NA_GPU:-0}"
case "$MODE" in
  check|core|all) [[ $# -le 1 ]] || exit 2 ;;
  train) [[ $# -eq 3 ]] || { echo "bash run_wsl.sh train R1_DIR CHAIN" >&2; exit 2; } ;;
  *) echo "bash run_wsl.sh [check|core|all|train R1_DIR CHAIN]" >&2; exit 2 ;;
esac
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "NA_GPU must be a numeric GPU index." >&2; exit 2; }
if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  export PATH="/usr/lib/wsl/lib:$PATH"
fi
if [[ ! -c /dev/dxg ]]; then
  echo "WSL GPU device /dev/dxg unavailable. Check WSL2 and the Windows NVIDIA driver. No experiment started." >&2
  exit 1
fi
for cmd in git curl sha256sum awk python3 nvidia-smi; do
  command -v "$cmd" >/dev/null || { echo "Missing command: $cmd" >&2; exit 1; }
done
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
nvidia-smi
python3 - <<'PY'
import ctypes
for lib in ('libcuda.so.1','libEGL.so.1'):
    ctypes.CDLL(lib)
    print('Loaded',lib)
PY
df -h "$HOME"
if [[ "$BASE" == /mnt/[a-z]/* || "$KIT" == /mnt/[a-z]/* ]]; then
  echo "For faster Git, pip and MJX access, prefer a directory under the WSL Linux home."
fi
ENVROOT="$BASE/.na-py310"
CONDA_BIN="$(type -P conda || true)"
if [[ -z "$CONDA_BIN" ]]; then
  for bin in "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    if [[ -x "$bin" ]]; then CONDA_BIN="$bin"; break; fi
  done
fi
if [[ ! -x "$ENVROOT/bin/python" && -z "$CONDA_BIN" ]] && ! command -v python3.10 >/dev/null; then
  echo "Need conda or python3.10 with venv in WSL. See WSL.md." >&2
  exit 1
fi
if [[ "$MODE" == check ]]; then
  echo "Host checks passed. The JAX/MJX test runs after requirements installation during core/all."
  exit 0
fi
mkdir -p "$BASE"
BASE="$(cd "$BASE" && pwd)"
ENVROOT="$BASE/.na-py310"
if [[ ! -x "$ENVROOT/bin/python" ]]; then
  if [[ "$MODE" == train ]]; then echo "Use the same NA_RUNS_DIR as the first evaluation." >&2; exit 1; fi
  if [[ -n "$CONDA_BIN" ]]; then
    "$CONDA_BIN" create -y -p "$ENVROOT" python=3.10 pip
  else
    python3.10 -m venv "$ENVROOT"
  fi
fi
if [[ -d "$ENVROOT/conda-meta" ]]; then
  [[ -n "$CONDA_BIN" ]] || { echo "Restore conda to PATH to activate the experiment environment." >&2; exit 1; }
  eval "$("$CONDA_BIN" shell.bash hook)"
  conda activate "$ENVROOT"
else
  export PATH="$ENVROOT/bin:$PATH"
fi
python - "$ENVROOT" <<'PY'
import sys
from pathlib import Path
if Path(sys.prefix).resolve()!=Path(sys.argv[1]).resolve() or sys.version_info[:2]!=(3,10):
    raise RuntimeError("Wrong environment, refusing to install dependencies")
PY
if [[ "$MODE" == train ]]; then
  exec bash "$KIT/run_r2.sh" "$2" "$3" "$GPU"
else
  exec bash "$KIT/run_r1.sh" "$BASE" "$GPU" "$MODE"
fi
