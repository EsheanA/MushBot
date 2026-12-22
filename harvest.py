"""Render a kinematic harvest from saved RGB-D cap predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from planning.candidates import generate_candidates
from simulation.cycle import plan, tray_layout


def load_scene(scene):
    caps, candidates = {}, {}
    for path in sorted(scene.glob("cap_*.npz")):
        key = int(path.stem.split("_")[1])
        with np.load(path) as data:
            caps[key] = {k: data[k] for k in ("xyz", "rgb", "uv")}
            candidates[key] = generate_candidates(data)
    if not caps:
        raise SystemExit(f"No cap files in {scene}")
    return caps, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, nargs="?")
    parser.add_argument("--picks", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs/harvest.mp4"))
    parser.add_argument("--image", type=Path, help="Matching RGB frame, for the intro")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.picks < 1 or args.out.suffix.lower() != '.mp4':
        parser.error("Choose a positive pick count and an .mp4 output")
    scene = args.scene
    if scene is None:
        folders = sorted({p.parent for p in Path('runs/connected/predictions').glob('*/cap_*.npz')})
        if len(folders) != 1:
            parser.error("Pass one folder of filtered cap files")
        scene = folders[0]
    caps, candidates = load_scene(scene)
    clouds = {k: cap["xyz"] for k, cap in caps.items()}
    slots, size = tray_layout(clouds, min(args.picks, len(caps)))
    picks = plan(clouds, candidates, slots)
    if not picks:
        raise SystemExit("No eligible grasp. No video written.")
    log = []
    for p in picks:
        print(f"{p.eligible} eligible on {p.available_caps} caps -> {p.name} ({p.score:.2f})")
        log.append(dict(target=p.name, score=p.score, eligible=p.eligible,
                        eligible_caps=p.available_caps, grasp=p.grasp,
                        world_release=p.destination.tolist()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(log, indent=2, allow_nan=False))
    if not args.plan_only:
        from simulation.movie import render
        image = args.image or next(Path("data/m18k").glob(f"*/images/{scene.name}.jpg"), None)
        render(caps, candidates, picks, slots, size, image, args.out)
        print(args.out.resolve())


if __name__ == "__main__":
    main()
