#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "${1:-}" != "--enable-motion" ]]; then
  cat >&2 <<'EOF'
This wrapper can start physical motion. It requires the explicit --enable-motion flag.
For default-safe inference, use scripts/run_vla_rollout.py without that flag.
Set VLA_CHECKPOINT and VLA_TASK before invoking this wrapper.
EOF
  exit 2
fi
shift

if [[ $# -ne 0 ]]; then
  echo "Pass checkpoint/task/duration through VLA_CHECKPOINT, VLA_TASK, and ROLLOUT_DURATION." >&2
  exit 2
fi
: "${VLA_CHECKPOINT:?Set VLA_CHECKPOINT to the trained pretrained_model checkpoint directory}"
: "${VLA_TASK:?Set VLA_TASK to the task instruction used in training}"
if [[ ! -f "$VLA_CHECKPOINT/config.json" ]]; then
  echo "Checkpoint must point to a LeRobot pretrained_model directory containing config.json: $VLA_CHECKPOINT" >&2
  exit 2
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export ELFIN_SERVO_ALLOW_MOTION=true
export ELFIN_SERVO_ALLOW_GRIPPER=true

exec uv run --project lerobot_robot_elfin5 lerobot-rollout \
  --policy.path="$VLA_CHECKPOINT" \
  --robot.type=elfin5 \
  --robot.id=elfin5-vla \
  --robot.robot_ip="${ELFIN_TCP_ROBOT_IP:-192.168.1.63}" \
  --robot.robot_port="${ELFIN_TCP_ROBOT_PORT:-10003}" \
  --robot.controller_robot_id="${ELFIN_TCP_ROBOT_ID:-0}" \
  --robot.wrist_camera_device="${ELFIN_CAMERA_WRIST_DEVICE:-/dev/video0}" \
  --robot.top_camera_device="${ELFIN_CAMERA_TOP_DEVICE:-/dev/video2}" \
  --robot.camera_width=640 \
  --robot.camera_height=480 \
  --robot.camera_fps=15 \
  --robot.control_hz=15 \
  --robot.allow_motion=true \
  --robot.allow_gripper=true \
  --robot.confirm_motion=true \
  --fps=15 \
  --duration="${ROLLOUT_DURATION:-60}" \
  --task="$VLA_TASK" \
  --device="${DEVICE:-cuda}" \
  --inference.type=rtc \
  --inference.rtc.enabled=true \
  --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=10 \
  --rename_map='{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --return_to_initial_position=false \
  --display_data=false
