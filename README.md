# MushBot

MushBot uses recorded RGB-D images to choose a suction point on a mushroom and simulate moving it to a collection tray. The central question is whether a gripper can approach a visible cap without hitting its neighbours. This is an independent project inspired by 4AG Robotics.

[**Watch the full ROS 2 demo (47 seconds, MP4)**](docs/MushBot-ROS2.mp4?raw=true)

[![A simulated suction gripper lifts a mushroom from a cluster and places it in a tray.](docs/harvest-preview.gif)](docs/MushBot-ROS2.mp4?raw=true)

The C++ planner found 49 possible grasps across 15 of the 32 detected caps. The replay shows how it chose a contact point and checked the remaining options after each of three simulated picks.

## Fine-tuning the vision model

I started with [Ultralytics YOLO26n-seg](https://docs.ultralytics.com/tasks/segment), an instance segmentation model pretrained on COCO. The [training script](perception/train.py) loads those weights and updates them using M18K images and annotated mushroom outlines. The [dataset configuration](mushroom.yaml) defines two classes, brown button and white button. I trained the baseline for 30 epochs at an image size of 640 pixels with batches of four.

The model predicts a separate pixel mask for each mushroom, even when several belong to the same class. That matters when two caps overlap in the image. A bounding box can include parts of both caps, while a good mask lets the robot sample depth from just the mushroom it wants to pick.

## From pixels to a pick

1. **Reconstruct each cap.** Deproject the depth pixels inside each predicted mask, filter statistical outliers and retain the largest connected patch.
2. **Propose contacts.** Use the distance transform to sample up to five points per cap at least 15 pixels apart. Check the projected cup radius against the mask and fit a local plane with PCA within a 5 mm neighbourhood.
3. **Check the approach.** Reject tilts above 45°, RMS plane errors above 0.5 mm and intersections between other caps' observed points and the gripper cylinder swept over a straight approach.
4. **Choose and move.** Rank remaining contacts by flatness (50%), verticality (30%) and edge clearance (20%). Simulate the selected pose, carry the rigidly attached point cloud to its tray slot, release it and rerank the remaining scene.

## Run the simulation

Use Python with NumPy, SciPy, OpenCV, Pillow and Ultralytics. Video export also requires FFmpeg with libx264 on PATH. With the M18K validation data in `data/m18k/valid` and the trained `best.pt` under `runs/segment/baseline_30/weights`, run

```sh
python check_scene.py --device cpu
python harvest.py --picks 3
```

If the filtered predictions already exist, only the second command is needed. It creates `runs/harvest.mp4` and a JSON file with the selected poses and scores. Use `--plan-only` to skip video encoding. If there are multiple scenes, pass the folder containing the desired `cap_*.npz` files as the first argument to `harvest.py`.

To test without the trained weights, run `python check_scene.py --labels` and pass the resulting scene folder from `runs/connected/labels` to the simulator. Run `python -m unittest discover -s tests` for the geometry and motion checks.

## ROS 2 and C++17

The [ROS 2 replay](ros2/README.md) connects Python perception and simulation nodes to a C++17 grasp planner. Run `bash ros2/run.sh` with Docker Desktop and filtered predictions available. The original Python-only video workflow remains independent.

After a verified ROS 2 run, use the Mac Python environment from the project root to render the saved decisions.

```sh
python render_ros.py
open runs/ros-harvest.mp4
```

The replay uses the targets, scores and release poses from `runs/ros-picks.json`. It reconstructs the contact geometry from the same filtered scene and animates the motion with the simulator. The log contains no frame-by-frame telemetry. If you have several scenes, pass the original scene folder to `render_ros.py`. Use `--log` and `--out` to choose different input and output paths.

## Scope

The camera scale and intrinsics are illustrative defaults. Only the straight gripper approach is checked against visible neighbouring points. Hidden surfaces, the full arm and the carried cap's path are outside that check. The simulation assumes rigid attachment and release, and reuses one recorded scene. Scores express preferences and cannot predict physical harvest success.
