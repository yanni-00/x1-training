#!/usr/bin/env bash
# Training entry for F1-29 SuperMimic Slow Walk V0 on Gradmotion/flux.
#
# Examples (startScript on GM must begin with `gm-run`):
#   gm-run bash cloud/start_train.sh --smoke
#   gm-run bash cloud/start_train.sh --num-envs 1024 --iters 30000
#
# Logs are tee'd to $LOG so the run can always be inspected even if console streaming lags.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${SUPERMIMIC_VENV:-$HOME/.cache/supermimic-venv}"
LOG="${TRAIN_LOG:-/tmp/supermimic_f1_slow_train.log}"
TASK="${SM_TASK:-SuperMimic-GenCoord-F1}"
NUM_ENVS=1024
ITERS=30000
MOTION="${MOTION_FILE:-$ROOT/datasets/f1_slow_walk_v1/packed}"
SAVE_INTERVAL=2000
ACTOR_OBS="proprio"
HISTORY_LENGTH=5
RUN_NAME="exp002_f1_slow_v0"
SMOKE_MODE=0
V1_MODE=0
MOTION_SET=0

export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1
export SM_MIX_MOTION="${SM_MIX_MOTION:-0.5}"
export SM_MIX_VELOCITY="${SM_MIX_VELOCITY:-0.5}"
export SM_VEL_RANGE="${SM_VEL_RANGE:-f1_slow}"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke)          SMOKE_MODE=1; ITERS=200; SAVE_INTERVAL=200; RUN_NAME="exp002_f1_slow_v0_smoke"; shift ;;
    --task)           TASK="$2"; shift 2 ;;
    --num-envs)       NUM_ENVS="$2"; shift 2 ;;
    --iters)          ITERS="$2"; shift 2 ;;
    --motion-file)    MOTION="$2"; MOTION_SET=1; shift 2 ;;
    --v1)             V1_MODE=1; shift ;;
    --save-interval)  SAVE_INTERVAL="$2"; shift 2 ;;
    --run-name)       RUN_NAME="$2"; shift 2 ;;
    *)                EXTRA_ARGS+=("$1"); shift ;;
  esac
done

# V1: mirror-augmented dataset + steady-label overrides + f53 stand-start slot.
if [ "$V1_MODE" = "1" ]; then
  if [ "$MOTION_SET" = "0" ]; then
    MOTION="$ROOT/datasets/f1_slow_walk_v1_mirror/packed"
  fi
  export SM_LABEL_OVERRIDE_DIR="$MOTION"
  EXTRA_ARGS+=(--runner.f53-group V1)
fi

mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
set -x
trap 'echo "[TRAP] exit=$? at $(date +%H:%M:%S); log is $LOG"; tail -n 40 "$LOG" || true' EXIT

echo "[$(date +%H:%M:%S)] === start_train.sh (F1 Slow Walk V0) ==="
echo "ROOT=$ROOT VENV=$VENV TASK=$TASK"
echo "num_envs=$NUM_ENVS iters=$ITERS save_interval=$SAVE_INTERVAL motion=$MOTION"
echo "SM_MIX_MOTION=$SM_MIX_MOTION SM_MIX_VELOCITY=$SM_MIX_VELOCITY SM_VEL_RANGE=$SM_VEL_RANGE"

if [ ! -x "$VENV/bin/python" ]; then
  echo "[info] venv missing -> running cloud/bootstrap.sh first (~6-10 min)"
  # In explicit --smoke mode, skip the duplicate 20-iter bootstrap smoke and run preflight + 200-iter directly.
  if [ "$SMOKE_MODE" = "1" ]; then
    SKIP_SMOKE=1 SMOKE_TASK="$TASK" bash "$ROOT/cloud/bootstrap.sh" "${BOOTSTRAP_BACKEND:---cu126}"
  else
    SMOKE_TASK="$TASK" bash "$ROOT/cloud/bootstrap.sh" "${BOOTSTRAP_BACKEND:---cu126}"
  fi
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
cd "$ROOT"

echo "[$(date +%H:%M:%S)] === preflight F1 ==="
"$VENV/bin/python" -u "$ROOT/tools/preflight_f1.py" --motion-file "$MOTION"

echo "[$(date +%H:%M:%S)] === training ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

set +e
"$VENV/bin/python" -u "$ROOT/supermimic/src/supermimic/scripts/train.py" "$TASK" \
  --num-envs "$NUM_ENVS" \
  --motion-file "$MOTION" \
  --runner.max-iterations "$ITERS" \
  --runner.save-interval "$SAVE_INTERVAL" \
  --runner.headless True \
  --runner.actor-obs "$ACTOR_OBS" \
  --runner.history-length "$HISTORY_LENGTH" \
  --runner.run-name "$RUN_NAME" \
  "${EXTRA_ARGS[@]}"
STATUS=$?
set -e

echo "[$(date +%H:%M:%S)] training exited with $STATUS"
echo "=== checkpoints ==="
find "$ROOT/logs" -name '*.pt' -o -name '*.onnx' 2>/dev/null | sort | tail -n 30 || true
exit "$STATUS"
