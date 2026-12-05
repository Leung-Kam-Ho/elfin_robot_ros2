#!/usr/bin/env bash
set -eo pipefail

TARGET_USER="${USER:-ubuntu}"
if [[ "$TARGET_USER" == "root" ]]; then
    TARGET_HOME="/root"
else
    TARGET_HOME="/home/${TARGET_USER}"
fi
DISPLAY_NUM="${VNC_DISPLAY:-1}"

cat << EOF > /etc/supervisor/conf.d/elfin_gazebo_sim.conf
[program:elfin_gazebo_sim]
command=/opt/elfin_ws/src/elfin_robot_ros2/docker/elfin_gazebo_sim.sh
user=${TARGET_USER}
environment=HOME="${TARGET_HOME}",DISPLAY=":${DISPLAY_NUM}",XAUTHORITY="${TARGET_HOME}/.Xauthority",ROS_DISTRO="foxy",ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}",ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}",VNC_DISPLAY="${DISPLAY_NUM}",SIM_GAZEBO_GUI="${SIM_GAZEBO_GUI:-true}",LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
autostart=true
autorestart=true
stopasgroup=true
killasgroup=true
priority=1000
startsecs=2
stdout_logfile=/tmp/elfin_gazebo_sim.log
stderr_logfile=/tmp/elfin_gazebo_sim.err.log

[program:elfin_gazebo_bridge]
command=/opt/elfin_ws/src/elfin_robot_ros2/docker/elfin_gazebo_bridge.sh
user=${TARGET_USER}
environment=HOME="${TARGET_HOME}",ROS_DISTRO="foxy",ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}",ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}",SIM_TCP_HOST="0.0.0.0",SIM_TCP_PORT="${SIM_TCP_PORT:-10004}",SIM_HTTP_HOST="0.0.0.0",SIM_HTTP_PORT="${SIM_HTTP_PORT:-6082}",SIM_INITIAL_JOINTS_DEG="${SIM_INITIAL_JOINTS_DEG:-74.09,-33.68,-129.51,-0.07,-84.70,-16.76}",SIM_INITIAL_GRIPPER_MM="${SIM_INITIAL_GRIPPER_MM:-90.0}"
autostart=true
autorestart=true
stopasgroup=true
killasgroup=true
priority=1005
startsecs=2
stdout_logfile=/tmp/elfin_gazebo_bridge.log
stderr_logfile=/tmp/elfin_gazebo_bridge.err.log
EOF

exec /entrypoint.sh "$@"
