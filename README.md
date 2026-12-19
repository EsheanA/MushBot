# MushroomRobot

I’m building a mushroom harvesting simulation to simulate engineering problems that could arise from the work the company 4AG Robotics does. For example, when several mushrooms grow tightly together, how can a robot find a point on one cap and reach it without disturbing its neighbours?

This is an independent project. I do not currently work for 4AG robotics. I’ve completed the first round of model fine-tuning. The next step is to turn the model’s predictions into 3D picking targets and test them in simulation.

## Fine-tuning the vision model

I started with [Ultralytics YOLO26n-seg](https://docs.ultralytics.com/tasks/segment), an instance segmentation model pretrained on COCO. The [training script](perception/train.py) loads those weights and updates them using M18K images and annotated mushroom outlines. The [dataset configuration](mushroom.yaml) defines two classes, brown button and white button. I trained the baseline for 30 epochs at an image size of 640 pixels with batches of four.

The model predicts a separate pixel mask for each mushroom, even when several belong to the same class. That matters when two caps overlap in the image. A bounding box can include parts of both caps, while a good mask lets the robot sample depth from just the mushroom it wants to pick.

## Architecture

| Stage | Role | Status |
| --- | --- | --- |
| Perception | Inspect [RGB images](perception/inspect_image.py) and [depth maps](perception/inspect_depth.py), then fine-tune the segmentation model on RGB images. | Baseline trained |
| 3D localization | Select a point inside each predicted mask and use the aligned depth map and camera calibration to locate it in 3D. | Planned |
| Pick planning | Compare candidate targets and choose an approach with enough clearance around nearby mushrooms. | Planned |
| Simulation | Run the planned approach and measure how close the gripper gets to the target and whether it touches neighbouring caps. | Planned |
