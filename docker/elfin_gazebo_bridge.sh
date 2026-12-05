#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="/opt/elfin_ws/src/elfin_robot_ros2"

source "/opt/ros/${ROS_DISTRO:-foxy}/setup.bash"
if [[ -f /app/install/setup.bash ]]; then
    source /app/install/setup.bash
fi

exec python3 "${REPO_ROOT}/elfin5/elfin5_ros2_gazebo/scripts/gazebo_vla_bridge.py"
