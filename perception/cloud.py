import numpy as np
from scipy.spatial import KDTree


def deproject(rgb, depth, mask, fx, fy, cx, cy, scale):
    """Return aligned XYZ, RGB and (u,v) rows. Scale converts raw depth to mm."""
    if depth.shape != mask.shape or depth.shape != rgb.shape[:2]:
        raise ValueError("Image, depth and mask must share the same pixel grid")
    if not np.isfinite([fx, fy, cx, cy, scale]).all() or min(fx, fy, scale) <= 0:
        raise ValueError("Invalid camera parameters")
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(float) * scale
    xyz = np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z))
    return xyz, rgb[v, u], np.column_stack((u, v))


def estimate_normal(points, index, k=100):
    """Camera coordinates. Include the selected point in the local patch."""
    if len(points) < k or k < 3:
        raise ValueError("Insufficient local samples")
    point = points[index]
    _, ids = KDTree(points).query(point, k=k)
    return fit_plane(points[ids], point)


def fit_plane(patch, point):
    """Fit a PCA plane and face the normal toward the camera at the origin."""
    if len(patch) < 3:
        raise ValueError("Insufficient local samples")
    centered = patch - patch.mean(axis=0)
    covariance = centered.T @ centered / len(patch)
    values, vectors = np.linalg.eigh(covariance)
    if values[1] <= 1e-10 or values[0] >= 0.5 * values[1]:
        raise ValueError("No clear plane in local patch")
    normal = vectors[:, 0]
    toward_camera = -point
    alignment = normal @ toward_camera / np.linalg.norm(toward_camera)
    if abs(alignment) < 1e-6:
        raise ValueError("Ambiguous normal at grazing angle")
    if alignment < 0:
        normal = -normal
    return normal, values
