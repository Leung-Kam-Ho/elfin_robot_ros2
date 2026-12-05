#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="/opt/elfin_ws/src/elfin_robot_ros2"
OVERLAY_DIR="/tmp/elfin_sim_overlay"
GUI="${SIM_GAZEBO_GUI:-true}"

# Wait for VNC X server if Gazebo GUI is enabled.
if [[ "$GUI" == "true" ]]; then
    for _ in $(seq 1 40); do
        if [[ -S "/tmp/.X11-unix/X${VNC_DISPLAY:-1}" ]]; then
            break
        fi
        sleep 0.5
    done
    sleep 1
fi

source "/opt/ros/${ROS_DISTRO:-foxy}/setup.bash"
if [[ -f /app/install/setup.bash ]]; then
    source /app/install/setup.bash
fi

# Build a fast local overlay of elfin5_ros2_gazebo from the mounted repo so
# edits to launch/world/xacro/config take effect without rebuilding the image.
mkdir -p "$OVERLAY_DIR"
cd "$OVERLAY_DIR"
colcon --log-base "${OVERLAY_DIR}/log" build \
    --base-paths "${REPO_ROOT}/elfin5/elfin5_ros2_gazebo" \
    --build-base "${OVERLAY_DIR}/build" \
    --install-base "${OVERLAY_DIR}/install" \
    --merge-install \
    --symlink-install \
    --cmake-args -DBUILD_TESTING=OFF

source "${OVERLAY_DIR}/install/setup.bash"

# Gazebo Classic software rendering works reliably inside noVNC when LIBGL_ALWAYS_SOFTWARE is set.
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export GAZEBO_MODEL_DATABASE_URI=""

# Clear any lingering Gazebo processes before relaunching.
pkill -9 gzserver gzclient 2>/dev/null || true

exec ros2 launch elfin5_ros2_gazebo elfin5_vla_sim.launch.py "gui:=${GUI}"
