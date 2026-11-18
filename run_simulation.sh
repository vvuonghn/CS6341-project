#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo 'Run this script INSIDE the ROS 2 Jazzy Docker container.' >&2
  exit 1
fi
# ROS setup scripts may reference unset variables.
set +u
source /opt/ros/jazzy/setup.bash
workspace="${SO101_WS:-$(cd .. && pwd)/cs6341-project}"
if [[ ! -f "$workspace/install/setup.bash" ]]; then
  echo "Missing $workspace/install/setup.bash. Build the ROS workspace first." >&2
  exit 1
fi
source "$workspace/install/setup.bash"
set -u
export ROS_DOMAIN_ID="${SO101_SIM_DOMAIN_ID:-71}"
export ROS_LOCALHOST_ONLY=1
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export DISPLAY="${DISPLAY:-:1}"
exec ros2 launch "$PWD/simulation.launch.py" "$@"
