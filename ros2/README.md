# ROS 2 Humble replay

Run this from the MushBot root with Docker Desktop running.

```bash
bash ros2/run.sh
```

The script builds the package with colcon, runs three nodes in a single container, and compares the resulting picks, scores, remaining candidate counts and tray poses to the original Python plan. The saved inputs are mounted read-only. The log is written to `runs/ros-picks.json`. For a faster test, skip the frame delays. You can also pass a scene directory and pick limit.

```bash
REALTIME=false bash ros2/run.sh
```

## What runs where

1. The Python node `perception_replay` loads filtered cap files, computes contact candidates and publishes one reliable, transient-local `/mushbot/scene`. The saved predictions come from the existing offline pipeline. No PyTorch or live camera is needed in Docker.
2. The C++17 node `grasp_planner` caches the scene. Its `/mushbot/next_pick` service accepts the scene ID and deposited cap IDs. It tests the swept gripper cylinder against the remaining point clouds, applies the tilt and flatness limits, and returns the highest-scoring candidate plus counts.
3. The Python node `harvest_simulator` uses the selected pose for the existing kinematic cycle. It publishes `/mushbot/phase` (String) and `/mushbot/gripper_pose` (PoseStamped), checks that the cap stayed in the tray and requests the next pick. It stops at the requested limit or when no option remains.

The custom messages retain explicit millimetres, pixel distances and degrees. Pose matrices are row-major in the simulated world frame. PoseStamped uses metres and a quaternion. The camera calibration, straight approach check and rigid attachment assumptions from the original demo still apply.

To inspect the graph during a real-time run, use `docker ps` to locate the container. In a second terminal run `docker exec -it <container-id> bash` and run the following commands.

```bash
source /ws/install/setup.bash
ros2 node list
ros2 service list
ros2 topic echo /mushbot/phase
```

## Test the C++ core without ROS

From the project root with your existing virtual environment active and a C++17 compiler installed, run the following command.

```bash
python ros2/test/parity.py
```

This compiles the same planner header into a temporary executable. It checks two small synthetic cases and compares every selection against Python until no candidate remains. To limit the comparison to one scene, pass its folder as an argument. This check does not exercise DDS or the ROS message bindings.
