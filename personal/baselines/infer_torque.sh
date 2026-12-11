#!/usr/bin/env bash
# Save missing simulator-control channels from two unmodified CPU MJX inferences.
set -euo pipefail
[[ $# == 2 || $# == 3 ]] || { echo "usage: PYTHON=python bash infer_torque.sh AUTHOR_DIR NEW_WORK_DIR [figure|payload]" >&2; exit 2; }
src=$(realpath "$1")
dest=$(realpath -m "$2")
py=$(realpath "${PYTHON:-$(command -v python3)}")
[[ $dest != "$src" && $dest != "$src/"* ]] || exit 2
[[ "$(git -C "$src" rev-parse HEAD)" == 3926da3d8631fbe7d7f42ac6f6d116608a001d03 ]]
git -C "$src" diff --exit-code HEAD -- .
mkdir "$dest"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$dest/cache"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$src"
case "${3:-payload}" in
  payload)
    echo 'e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b  checkpoints/omx_weight_all_ema.pkl' | sha256sum --check -
    echo '661dcce5c756e32e6eca565d11f26ac1c4b3333655b793183659bd7784cfad69  configs/weight_all.yaml' | sha256sum --check -
    cfg=weight_all
    model=omx_weight_all_ema
    base=weight
    pairs=('go_up_stay_400g go_up_and_stay_still_with_object_400g' 'pick_place_500g pick_place_object_500g')
    ;;
  figure)
    echo 'edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776  checkpoints/omx_force_sensor.pkl' | sha256sum --check -
    echo 'a09b50080df7d03b6e5a17f5920b720b1a3cb543a24debee0202f9d2119fbc9a  configs/force_sensor.yaml' | sha256sum --check -
    cfg=force_sensor
    model=omx_force_sensor
    base=force_sensor
    pairs=('force_x_minus force_x_minus' 'force_y_minus force_y_minus')
    ;;
  *) exit 2 ;;
esac
for pair in "${pairs[@]}"; do
    read -r task folder <<< "$pair"
    "$py" -s -B infer_actuator.py --robot omx --config "configs/$cfg.yaml" \
        --checkpoint "checkpoints/$model.pkl" --csv "data/$base/$folder/test/001.csv" \
        --out "$dest/$task.npz" > "$dest/$task.txt" 2>&1
    echo "$task exit=$?"
done
