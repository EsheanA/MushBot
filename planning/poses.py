import numpy as np


def rotation_from_normal(normal):
    """Gripper +Z points toward the cap."""
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) < 1e-8:
        raise ValueError("Expected a nonzero finite 3D normal")
    z = -n / np.linalg.norm(n)
    reference = np.array([0., 1., 0.])
    if abs(reference @ z) > 0.99:
        reference = np.array([1., 0., 0.])
    x = np.cross(reference, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def transform(rotation, position):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def inverse_transform(T):
    R = T[:3, :3]
    return transform(R.T, -R.T @ T[:3, 3])


def transform_points(T, points):
    """Apply R p + t to each row of an N by 3 array."""
    return points @ T[:3, :3].T + T[:3, 3]


def grasp_poses(point, normal, clearance=50.0):
    R = rotation_from_normal(normal)
    contact = transform(R, point)
    pre = transform(R, point - clearance * R[:, 2])
    return pre, contact
