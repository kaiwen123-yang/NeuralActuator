# Source inside a dedicated experiment shell. This file does not change the login shell.
export NA_RUNS_DIR="${NA_RUNS_DIR:-$HOME/research/NA-runs}"
export NA_GPU=0 CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export NA_FONT="${NA_FONT:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}"
export MPLCONFIGDIR="$NA_RUNS_DIR/cache/mpl" PIP_CACHE_DIR="$NA_RUNS_DIR/cache/pip"
export PATH="$NA_RUNS_DIR/.na-py310/bin:$PATH"
unset PYTHONPATH PYTHONHOME
# Restrict any driver override to the process with the matching kernel module.
compat="$NA_RUNS_DIR/compat/extracted/usr"
if [[ -r /sys/module/nvidia/version ]]; then
    v="$(cat /sys/module/nvidia/version)"
    if [[ -r "$compat/lib/x86_64-linux-gnu/libcuda.so.$v" && -r "$compat/lib/x86_64-linux-gnu/libnvidia-ml.so.$v" ]]; then
        export LD_LIBRARY_PATH="$compat/lib/x86_64-linux-gnu"
        export PATH="$compat/bin:$PATH"
    fi
fi
unset compat v
export NA_POST="$NA_RUNS_DIR/tools/post"
export NA_KIT="$NA_RUNS_DIR/linux-kit"
export NA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
