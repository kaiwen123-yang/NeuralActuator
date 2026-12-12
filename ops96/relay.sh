#!/usr/bin/env bash
# D54 one-shot event waiter, never a recurring or timed job.
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${NA_ROOT:?NA_ROOT must point to the active D54 project}"
cd "$root"
source "$kit/server96/activate.sh"
export PYTHONPATH="$kit/ops96:$kit/server96" WIDE_KIT="$kit"
export CUDA_MPS_PIPE_DIRECTORY="$(cat state/current-wide-production.txt)/pipe"
export CUDA_MPS_LOG_DIRECTORY="$(cat state/current-wide-production.txt)/logs"
case "${2:-}" in
  P) export RELAY_EXPECTED_RUN='P1-franka_lift_hold-egr_mn9i' ;;
  W) export RELAY_EXPECTED_RUN='W1-weight_all-znegww3m' ;;
  *) exit 2 ;;
esac
case "$1" in
  check|wait) exec taskset -c 22,23 python -B -u "$kit/ops96/relay.py" "$1" "$2" ;;
  *) exit 2 ;;
esac
