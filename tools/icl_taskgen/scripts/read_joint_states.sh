#!/usr/bin/env bash
# Read one /joint_states message from the running OB15 bringup (read-only).
set -eo pipefail
source /opt/ros/humble/setup.bash
timeout 15 ros2 topic echo --once /joint_states
