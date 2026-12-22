"""Sample possible suction contacts on one filtered cap. No ranking or collisions yet."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import KDTree

from perception.cloud import fit_plane
from planning.poses import grasp_poses, inverse_transform, transform_points


def edge_distances(uv):
    """Distance to the nearest background pixel, in the original point order."""
    # Crop to this cap. A one-pixel background border handles all four edges.
    u, v = (uv - uv.min(axis=0) + 1).T
    mask = np.zeros((v.max() + 2, u.max() + 2), dtype=bool)
    mask[v, u] = True
    return distance_transform_edt(mask)[v, u]


def sample_candidates(uv, edges, radii, count=5, separation=15.0):
    """Greedily spread candidate centres across areas with enough image clearance."""
    if count < 1 or not np.isfinite(separation) or separation <= 0:
        raise ValueError("Count and pixel separation must be positive")
    scores = np.where(edges > radii, edges, -np.inf)
    selected = []
    for _ in range(count):
        if not np.isfinite(scores).any():
            break
        i = int(np.argmax(scores))
        selected.append(i)
        scores[np.linalg.norm(uv - uv[i], axis=1) < separation] = -np.inf
    return selected


def generate_candidates(cap, radius_mm=5.0, count=5, separation=15.0):
    """Consume the existing cap NPZ arrays. Return candidates in sampling order."""
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("Cup radius must be finite and positive")
    xyz, uv = cap['xyz'], cap['uv']
    if len(xyz) != len(uv):
        raise ValueError("Expected matching XYZ and UV rows")
    if not len(xyz):
        return []

    world_camera = cap['world_camera']
    points = transform_points(inverse_transform(world_camera), xyz)
    depth = points[:, 2]  # Optical depth, not world height.
    fx, fy = cap['camera'][:2]
    if not np.isfinite(points).all() or np.any(depth <= 0):
        raise ValueError("Expected finite points in front of the camera")
    if not np.isfinite([fx, fy]).all() or min(fx, fy) <= 0:
        raise ValueError("Expected positive focal lengths")

    # Conservative for unequal focal lengths under the front-facing approximation.
    radii = max(fx, fy) * radius_mm / depth
    edges = edge_distances(uv)
    indices = sample_candidates(uv, edges, radii, count, separation)
    tree = KDTree(points)
    candidates = []
    for i in indices:
        ids = tree.query_ball_point(points[i], r=radius_mm)
        if len(ids) < 3:
            continue
        try:
            normal, values = fit_plane(points[ids], points[i])
        except ValueError:
            continue  # Collinear, ambiguous or too noisy for a stable normal.

        normal_world = world_camera[:3, :3] @ normal
        pre, contact = grasp_poses(points[i], normal)
        candidates.append(dict(
            index=i, uv=uv[i].tolist(), p=xyz[i].tolist(), n=normal_world.tolist(),
            edge_px=float(edges[i]), radius_px=float(radii[i]), radius_mm=radius_mm,
            neighbors=len(ids), rms_mm=float(np.sqrt(max(0.0, values[0]))),
            tilt_deg=float(np.degrees(np.arccos(np.clip(normal_world[2], -1, 1)))),
            world_pre=(world_camera @ pre).tolist(),
            world_contact=(world_camera @ contact).tolist(),
        ))
    return candidates
