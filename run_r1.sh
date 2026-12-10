#!/usr/bin/env bash
# First-stage reproduction. No robot access or commands. Run inside an isolated Python 3.10 env.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${1:?Use bash run_r1.sh NEW_WORK_DIRECTORY [gpu_index] [core|all]}"
GPU="${2:-0}"
MODE="${3:-core}"
[[ "$MODE" == core || "$MODE" == all ]] || exit 2
[[ "$GPU" =~ ^[0-9]+$ ]] || exit 2
if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then export PATH="/usr/lib/wsl/lib:$PATH"; fi
for bin in git curl sha256sum python nvidia-smi; do command -v "$bin" >/dev/null; done
python - <<'PY'
import os, sys
if sys.version_info[:2]!=(3,10) or (sys.prefix==sys.base_prefix and os.getenv("CONDA_DEFAULT_ENV","base")=="base"):
    raise SystemExit("Activate an isolated non-base Python 3.10 environment first")
PY
nvidia-smi -L
mkdir -p "$BASE"
BASE="$(cd "$BASE" && pwd)"
RUN="$(mktemp -d "$BASE/NA-R1-XXXXXXXX")"
echo "R1 working directory: $RUN"
exec > >(tee "$RUN/console.log") 2>&1
trap 'echo "Stopped at line $LINENO. Keep this run for diagnosis: $RUN"' ERR
cd "$RUN"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES="$GPU" PYTHONNOUSERSITE=1
REV=3926da3d8631fbe7d7f42ac6f6d116608a001d03
git init -q upstream
git -C upstream remote add origin https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git
git -C upstream -c core.autocrlf=false fetch --depth=1 origin "$REV"
git -C upstream -c core.autocrlf=false checkout -q --detach "$REV"
test "$(git -C upstream rev-parse HEAD)" = "$REV"
git -C upstream show -s --format=fuller HEAD > revision.txt
cd upstream/NeuralActuator
python "$KIT/audit_nad.py" . "$RUN/raw_audit" --full
python -m pip install -r requirements.txt
python -m pip freeze > "$RUN/environment.txt"
nvidia-smi > "$RUN/gpu.txt"
python -m pip check
python -B "$KIT/selftest.py"
python -B "$KIT/test_r1.py"
python -B "$KIT/gpu_check.py" | tee "$RUN/gpu_check.txt"
mkdir -p outputs checkpoints
get_ckpt() {
  local name="$1" sha
  sha="$(awk -v p="$name" '$2==p {print $1}' "$KIT/weights.sha256")"
  [[ "$sha" =~ ^[0-9a-f]{64}$ ]]
  curl --fail --location --retry 3 --output "checkpoints/$name.part" \
    "https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/download/neuralactuator-weights-v1.0/$name"
  printf '%s  %s\n' "$sha" "checkpoints/$name.part" | sha256sum --check -
  mv "checkpoints/$name.part" "checkpoints/$name"
}
run_eval() {
  get_ckpt "$2"
  bash "scripts/eval_$1.sh" "checkpoints/$2" "$GPU"
  test -s "outputs/${1}_eval.json"
}
run_eval weight_all omx_weight_all_ema.pkl
python "$KIT/audit_nad.py" . "$RUN/weight_metrics" --rollouts outputs/weight_all_rollouts
python infer_actuator.py --robot omx --checkpoint checkpoints/omx_weight_all_ema.pkl \
 --config configs/weight_all.yaml --csv data/weight/pick_place_object_500g/test/001.csv \
 --force_only --out outputs/pick_place_500g_measured.npz
run_eval force_sensor omx_force_sensor.pkl
if [[ "$MODE" == all ]]; then
  run_eval no_load_no_gripper omx_no_load_no_gripper.pkl
  run_eval no_load_with_gripper omx_no_load_with_gripper.pkl
  run_eval motor_condition omx_motor_condition.pkl
  python eval_motor_condition_baselines.py --ours_json outputs/motor_condition_eval.json
  run_eval so101_weight so101_weight.pkl
  run_eval franka_lift_hold franka_lift_hold.pkl
fi
git diff --exit-code -- . ':!outputs' ':!checkpoints'
python -B "$KIT/check_r1.py" "$RUN" "$MODE"
echo "Completed release-weight eval ($MODE) only. See $RUN. No retraining, BC or hardware execution."
