#!/usr/bin/env bash
# Original training scripts without edits, isolated git worktree for each chain.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R1="${1:?bash run_r2.sh R1_RUN_DIR chain [gpu_index]}"
R1="$(cd "$R1" && pwd)"
CHAIN="${2:?choose weight, sensor, free, motor, so101, franka, so101_extended, or subsets}"
GPU="${3:-0}"
[[ "$GPU" =~ ^[0-9]+$ ]]
case "$CHAIN" in
  weight) jobs=(weight_all weight_all_ft1 weight_all_ft2 no_load_no_gripper_ft) ;;
  sensor) jobs=(force_sensor) ;;
  free) jobs=(no_load_no_gripper no_load_with_gripper) ;;
  motor) jobs=(motor_condition) ;;
  so101) jobs=(so101_weight) ;;
  franka) jobs=(franka_lift_hold franka_lift_hold_ft1 franka_lift_hold_ft2) ;;
  so101_extended) jobs=(so101_extended so101_extended_ft) ;;
  subsets) jobs=(lift_hold pick_place) ;;
  *) echo "Unknown chain" >&2; exit 2 ;;
esac
REV=3926da3d8631fbe7d7f42ac6f6d116608a001d03
test "$(git -C "$R1/upstream" rev-parse HEAD)" = "$REV"
test -s "$R1/weight_metrics/summary.json"
test -s "$R1/upstream/NeuralActuator/outputs/force_sensor_eval.json"
export CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1
python -B "$KIT/gpu_check.py"
RUN="$(mktemp -d "$R1/NA-R2-$CHAIN-XXXXXXXX")"
exec > >(tee "$RUN/train.log") 2>&1
trap 'echo "Check outputs before retry: $RUN line $LINENO"' ERR
echo "$RUN"
git -C "$R1/upstream" -c core.autocrlf=false worktree add --detach "$RUN/code" "$REV"
cd "$RUN/code/NeuralActuator"
mkdir -p outputs
python "$KIT/audit_nad.py" . "$RUN/raw_audit" --full
python -m pip freeze > "$RUN/environment.txt"
for job in "${jobs[@]}"; do
  echo "Training $job"
  parent="$(awk '$1=="resume_from:" {print $2}' "configs/$job.yaml")"
  if [[ -n "$parent" ]]; then test -s "$parent"; sha256sum "$parent"; fi
  bash "scripts/train_$job.sh" "$GPU"
  find outputs -type f -name "${job}_params*.pkl" -print -quit | grep -q .
done
find outputs -type f -name '*.pkl' -exec sha256sum {} + > "$RUN/produced.sha256"
echo "Training chain complete. Evaluate its checkpoints separately and identify the selection rule."
