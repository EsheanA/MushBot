import numpy as np
from scipy.spatial import KDTree


def remove_outliers(points, k=20, alpha=2.0):
    if k < 1 or len(points) <= k:
        raise ValueError("Insufficient points or invalid k")

    tree = KDTree(points)

    distances, _ = tree.query(points, k=k + 1)

    mean_distances = np.mean(
        distances[:, 1:],
        axis=1
    )

    mu = np.mean(mean_distances)
    sigma = np.std(mean_distances)

    threshold = mu + alpha * sigma

    inliers = mean_distances <= threshold

    return points[inliers], inliers