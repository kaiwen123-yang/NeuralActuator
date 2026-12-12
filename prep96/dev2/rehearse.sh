#!/usr/bin/env bash
# Only recordings and sources. No ROS node, serial port, CAN, camera or movement.
set -euo pipefail
umask 077
tools="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${1:?pinned dev2 repository}"
repo="$PWD"
work="${2:?new workspace with private/input_dev2 and acquisition}"
src="$HOME/research/NA-runs/NA-R1-7u9ih7fM/upstream/NeuralActuator"
test ! -e "$work/public" && test -f "$work/private/input_dev2/appendix_f.py" || exit 3
mkdir -p "$work"/{tmp,public,logs,cache}
source native/activate.sh
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORM_NAME=cpu JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo/native"
export MPLCONFIGDIR="$work/cache" TMPDIR="$work/tmp" JAX_COMPILATION_CACHE_DIR="$work/jax-cache"
export NA_CHECK_OMX="$src"
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
test "$(git -C "$src" rev-parse HEAD)" = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"
test "$(git rev-parse HEAD)" = "3ec58822c7d2f5161346459161f74eba4600d9d4"
nice -n 12 python -B native/test_piper_offline.py >"$work/logs/test_piper.log" 2>&1
tail -5 "$work/logs/test_piper.log"
nice -n 12 python -B native/piper_model.py "$HOME/research" "$work/private/model" >"$work/logs/model.log" 2>&1
nice -n 12 python -B native/trial_ledger.py "$work/private/forms" >"$work/logs/forms.log" 2>&1
nice -n 12 python -B native/piper_audit.py "$HOME/research" "$work/private/history" >"$work/logs/history.log" 2>&1
tail -c 340 "$work/logs/history.log";echo
date -Is
python -B "$tools/readiness.py" "$repo" "$src" "$work" stage01 >"$work/logs/stage01.log"
python -B "$tools/gauge_files.py" templates "$work/public/gauge"
python -B "$tools/interfaces.py" "$repo" "$src" "$work" >"$work/logs/interfaces.log"
"$work/acquisition/bin/python" -IB "$tools/messages.py" "$src" "$work/public/wire" "$work/incoming"
mkdir "$work"/public/{piper,templates}
cp "$work"/private/forms/{OMX.tsv,PIPER_H_PC.tsv,collection.tsv,metadata.template.json,frame.template.json,verification.json} "$work/public/templates/"
cp "$work"/private/model/{inertia.tsv,joints.tsv,sources.json} "$work/public/piper/"
cp "$work"/private/history/{audit.json,demos.tsv,can-streams.tsv} "$work/public/piper/"
