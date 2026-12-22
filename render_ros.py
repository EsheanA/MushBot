"""Render a ROS 2 pick log against the original filtered scene, without reranking."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from harvest import load_scene
from simulation.cycle import Pick, release_pose, tray_layout


def replay(caps, candidates, rows):
    if not rows:
        raise ValueError("The log contains no deposits")
    clouds = {key: cap["xyz"] for key, cap in caps.items()}
    # The simulator allocates one slot per requested pick. If it ran out of
    # feasible grasps, some slots may be empty. Recover the layout from pick 1.
    slots = None
    picks, seen = [], set()
    for i, row in enumerate(rows):
        name = row["target"]
        if not re.fullmatch(r"[0-9]+[A-Z]", name):
            raise ValueError(f"Invalid target {name}")
        key, letter = int(name[:-1]), name[-1]
        index = ord(letter) - ord("A")
        if key in seen or key not in clouds or index >= len(candidates[key]):
            raise ValueError(f"Repeated or missing target {name}. Check the scene folder.")
        seen.add(key)
        grasp = candidates[key][index]
        pose = np.asarray(row["world_release"], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid release pose for {name}")
        if slots is None:
            for count in range(len(rows), len(clouds) + 1):
                trial, size = tray_layout(clouds, count)
                expected = release_pose(clouds[key], grasp, trial[0])
                if np.allclose(pose, expected, atol=1e-7, rtol=0):
                    slots = trial
                    break
        if slots is None or not np.allclose(
            pose, release_pose(clouds[key], grasp, slots[i]), atol=1e-7, rtol=0
        ):
            raise ValueError(f"{name} does not match this scene and tray. Check the log.")
        picks.append(Pick(key, letter, row["score"], grasp, row["eligible"],
                          row["eligible_caps"], pose))
    return picks, slots, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, nargs="?")
    parser.add_argument("--log", type=Path, default=Path("runs/ros-picks.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/ros-harvest.mp4"))
    args = parser.parse_args()
    if args.out.suffix.lower() != ".mp4" or args.out.resolve() == args.log.resolve():
        parser.error("Select a separate MP4 output path")
    if not args.log.is_file():
        parser.error(f"Missing {args.log}. Run the ROS 2 simulation first.")
    scene = args.scene
    if scene is None:
        folders = {p.parent for p in Path("runs/connected/predictions").glob("*/cap_*.npz")}
        if len(folders) != 1:
            parser.error("Pass the same scene folder you used for the ROS 2 run")
        scene = folders.pop()
    caps, candidates = load_scene(scene)
    try:
        picks, slots, size = replay(caps, candidates, json.loads(args.log.read_text()))
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot replay {args.log}. {exc}")
    from simulation.movie import render
    image = next(Path("data/m18k").glob(f"*/images/{scene.name}.jpg"), None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render(caps, candidates, picks, slots, size, image, args.out, ros_replay=True)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
