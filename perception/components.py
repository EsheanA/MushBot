"""Select the largest 8-connected patch of surviving image pixels."""
import cv2
import numpy as np


def largest_component(uv):
    """Boolean row selector for aligned pixel, XYZ and RGB arrays."""
    uv = np.asarray(uv)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.issubdtype(uv.dtype, np.integer):
        raise ValueError("Expected integer pixel pairs (u, v)")
    if not len(uv):
        return np.zeros(0, dtype=bool)

    # Crop to this instance. The offset doesn't affect pixel adjacency.
    u, v = (uv - uv.min(axis=0)).T
    mask = np.zeros((int(v.max()) + 1, int(u.max()) + 1), dtype=np.uint8)
    mask[v, u] = 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # Label zero is background. Add one back after excluding it.
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return labels[v, u] == largest
