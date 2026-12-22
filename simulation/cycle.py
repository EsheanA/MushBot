"""Greedy pick and place on a single snapshot of visible cap surfaces."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from planning.ranking import rank_grasps
from simulation.attachment import attach, move_attached


@dataclass
class Pick:
    key: int
    letter: str
    score: float
    grasp: dict
    eligible: int
    available_caps: int
    destination: np.ndarray

    @property
    def name(self):
        return f"{self.key}{self.letter}"


def tray_layout(clouds, count):
    """Size each tray slot to fit any cap, with a gap between bounding boxes."""
    all_points = np.vstack(list(clouds.values()))
    size = max(np.ptp(p[:, :2], axis=0).max() for p in clouds.values()) + 16.
    right = all_points[:, 0].max()
    middle = (all_points[:, 1].min() + all_points[:, 1].max()) / 2
    slots = np.array([[right + 30 + size/2, middle + ((count-1)/2-i)*size, 28.]
                      for i in range(count)])
    return slots, size


def release_pose(cap, grasp, slot):
    # Put the lowest observed point on the tray and centre its XY bounds.
    anchor = (cap.min(axis=0) + cap.max(axis=0)) / 2
    anchor[2] = cap[:, 2].min()
    destination = np.array(grasp['world_contact'], dtype=float)
    destination[:3, 3] += slot - anchor
    return destination


def plan(clouds, candidates, slots):
    """Recompute collisions after each simulated removal, keeping the source intact."""
    remaining = clouds.copy()
    picks = []
    for slot in slots:
        if not remaining:
            break
        ranked = rank_grasps(remaining, candidates)
        if not ranked:
            break
        score, key, letter, grasp = ranked[0]
        cap = remaining.pop(key)
        destination = release_pose(cap, grasp, slot)
        picks.append(Pick(key, letter, score, grasp, len(ranked),
                          len({row[1] for row in ranked}), destination))
    return picks


def ease(t):
    return t*t*(3-2*t)


def motion(pick, previous, travel_z, fps):
    """Yield phase, progress, world-from-gripper pose, and attachment state."""
    pre = np.array(pick.grasp['world_pre'])
    contact = np.array(pick.grasp['world_contact'])
    place = pick.destination
    above, over_tray = pre.copy(), place.copy()
    above[2, 3] = over_tray[2, 3] = travel_z
    start = above if previous is None else previous
    # The empty return is the only move that changes the wrist orientation.
    phases = [
        ('Return', 1.6 if previous is not None else 0, above, False),
        ('Align', 1.1, pre, False),
        ('Approach', 1.25, contact, False),
        ('Attach', .50, contact, True),
        ('Lift', 1.20, pre, True),
        ('Raise', .65, above, True),
        ('Transfer', 2.10, over_tray, True),
        ('Lower', 1.35, place, True),
        ('Release', .50, place, False),
        ('Retract', 1.10, over_tray, False),
    ]
    for phase, seconds, end, held in phases:
        frames = round(seconds * fps)
        if phase == 'Return' and frames:
            turn = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], end[:3, :3]]))
        for frame in range(1, frames+1):
            t = ease(frame/frames)
            pose = start.copy()
            pose[:3, 3] += t * (end[:3, 3] - start[:3, 3])
            if phase == 'Return':
                pose[:3, :3] = turn(t).as_matrix()
            yield phase, t, pose, held
        start = end


def simulate(clouds, picks, fps=24):
    """Only a held cap follows the tool. Released caps stay in their tray slots."""
    scene = clouds.copy()
    travel_z = max(p[:, 2].max() for p in clouds.values()) + 85
    previous = None
    for index, pick in enumerate(picks):
        local = attach(scene[pick.key], np.array(pick.grasp['world_contact']))
        for phase, t, pose, held in motion(pick, previous, travel_z, fps):
            if held:
                scene[pick.key] = move_attached(local, pose)
            yield index, phase, t, pose, scene.copy()
            previous = pose
