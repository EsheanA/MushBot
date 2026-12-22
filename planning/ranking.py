"""Choose the next grasp from a static snapshot of the visible caps."""
import numpy as np

from planning.poses import inverse_transform, transform_points


def approach_blocked(candidate, obstacles, length=30.0):
    """Check the cylinder swept by a straight approach in the contact frame."""
    contact = np.asarray(candidate["world_contact"])
    pre = np.asarray(candidate["world_pre"])
    local = inverse_transform(contact)
    start = local @ pre
    if not np.allclose(start[:3, :3], np.eye(3)) or not np.allclose(start[:2, 3], 0) or start[2, 3] > 0:
        raise ValueError("Expected a straight approach along gripper +Z")

    x, y, z = transform_points(local, obstacles).T
    inside_radius = x*x + y*y <= candidate["radius_mm"]**2
    inside_length = (start[2, 3] - length <= z) & (z <= 0)
    return bool(np.any(inside_radius & inside_length))


def score(candidate, obstacles):
    """Return a heuristic score out of 100, or None for a rejected candidate."""
    error, tilt = candidate["rms_mm"], candidate["tilt_deg"]
    edge, radius = candidate["edge_px"], candidate["radius_px"]
    if not np.isfinite([error, tilt, edge, radius]).all():
        return None
    if error > 0.5 or tilt > 45 or edge <= radius or approach_blocked(candidate, obstacles):
        return None

    flatness = 1 - error / 0.5
    vertical = 1 - tilt / 45
    clearance = 1 - radius / edge
    return 100 * (0.5 * flatness + 0.3 * vertical + 0.2 * clearance)


def rank_grasps(clouds, candidates):
    """Keep all eligible alternatives and sort highest first."""
    ranked = []
    for cap_id, points in clouds.items():
        others = [xyz for key, xyz in clouds.items() if key != cap_id]
        obstacles = np.vstack(others) if others else np.empty((0, 3))
        for i, candidate in enumerate(candidates[cap_id]):
            quality = score(candidate, obstacles)
            if quality is not None:
                ranked.append((quality, cap_id, chr(65+i), candidate))
    return sorted(ranked, key=lambda entry: entry[0], reverse=True)
