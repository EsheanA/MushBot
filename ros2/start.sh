#!/bin/bash
set -eo pipefail
source /ws/install/setup.bash
export PYTHONPATH="/project:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
bin=/ws/install/mushbot_ros/lib/mushbot_ros
"$bin/grasp_planner" &
planner=$!
python3 "$bin/perception_node.py" &
perception=$!
trap 'kill "$planner" "$perception" 2>/dev/null || true' EXIT
python3 "$bin/simulation_node.py" --ros-args -p "picks:=${PICKS:-3}" -p "realtime:=${REALTIME:-true}"
python3 /ws/verify.py /scene /output/ros-picks.json "${PICKS:-3}"
