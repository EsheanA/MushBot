#!/bin/bash
# Usage: bash ros2/run.sh [scene-folder] [number-of-picks]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ -n "${1:-}" ]]; then
  scene=$(cd "$1" && pwd)
else
  shopt -s nullglob
  scenes=("$root"/runs/connected/predictions/*/)
  if [[ ${#scenes[@]} != 1 ]]; then
    echo 'Pass one folder of filtered predictions as the first argument.' >&2
    exit 1
  fi
  scene=${scenes[0]}
fi
ls "$scene"/cap_*.npz >/dev/null
mkdir -p "$root/runs"
docker build -t mushbot:humble "$root/ros2"
docker run --rm --init --shm-size=256m \
  -v "$root:/project:ro" -v "$scene:/scene:ro" -v "$root/runs:/output" \
  -e "PICKS=${2:-3}" -e "REALTIME=${REALTIME:-true}" \
  mushbot:humble
echo "Verified $root/runs/ros-picks.json"
