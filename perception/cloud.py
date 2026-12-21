import numpy as np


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
