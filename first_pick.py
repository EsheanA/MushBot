"""Run one simulated approach, attachment and lift from the filtered predictions."""
from pathlib import Path
import argparse
import numpy as np

from planning.candidates import generate_candidates
from planning.ranking import rank_grasps
from simulation.attachment import attach, move_attached


def pick_frames(points, grasp, steps=40):
    """Only the gripper moves before contact. After contact the cap follows."""
    pre = np.asarray(grasp['world_pre'])
    contact = np.asarray(grasp['world_contact'])
    for t in np.linspace(0, 1, steps, endpoint=False):
        # Fixed orientation. Ease the speed in and out at both ends.
        fraction = t*t*(3-2*t)
        pose = pre.copy()
        pose[:3, 3] += fraction * (contact[:3, 3] - pre[:3, 3])
        yield 'Approach', pose, points

    local = attach(points, contact)
    for _ in range(steps//4):
        yield 'Contact', contact, points

    for t in np.linspace(0, 1, steps+1):
        pose = contact.copy()
        pose[:3, 3] += t*t*(3-2*t) * (pre[:3, 3] - contact[:3, 3])
        yield 'Lift', pose, move_attached(local, pose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path, nargs='?')
    parser.add_argument('--out', type=Path, default=Path('runs/first-pick.gif'))
    args = parser.parse_args()
    scene = args.scene
    if scene is None:
        folders = sorted({p.parent for p in Path('runs/connected/predictions').glob('*/cap_*.npz')})
        if len(folders) != 1:
            parser.error('Pass the folder containing one scene of cap_*.npz files')
        scene = folders[0]

    clouds, colors, candidates = {}, {}, {}
    for path in sorted(scene.glob('cap_*.npz')):
        key = int(path.stem.split('_')[1])
        with np.load(path) as cap:
            clouds[key], colors[key] = cap['xyz'], cap['rgb']
            candidates[key] = generate_candidates(cap)

    ranked = rank_grasps(clouds, candidates)
    if not ranked:
        raise SystemExit("No eligible grasp in this scene. No new preview generated.")
    quality, key, letter, grasp = ranked[0]
    label = f'Cap {key}{letter}'
    print(f'{len(ranked)} eligible candidates on {len(set(row[1] for row in ranked))} caps')
    print(f'{label} scored {quality:.2f}/100. Contact pixel {grasp["uv"]}')
    print('Contact XYZ', np.round(grasp['p'], 2), 'Normal', np.round(grasp['n'], 3))
    frames = pick_frames(clouds[key], grasp)

    from simulation.preview import render
    render(frames, clouds, colors, key, label, grasp, args.out)
    print(args.out.resolve())


if __name__ == '__main__':
    main()
