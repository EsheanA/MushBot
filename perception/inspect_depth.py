from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

root = Path("data/m18k/valid")

image_path = next(
    p for p in (root / "images").glob("*.jpg")
    if (root / "depth" / f"{p.stem}.npy").exists()
)

depth_path = root / "depth" / f"{image_path.stem}.npy"

image = cv2.cvtColor(
    cv2.imread(str(image_path)),
    cv2.COLOR_BGR2RGB
)

depth = np.load(depth_path)

valid = depth[np.isfinite(depth) & (depth > 0)]

print("RGB shape:", image.shape)
print("Depth shape:", depth.shape)
print("Depth data type:", depth.dtype)
print("Min depth:", valid.min())
print("Max depth:", valid.max())
print("Median depth:", np.median(valid))

fig, axes = plt.subplots(1, 2)

axes[0].imshow(image)
axes[0].set_title("RGB Image")

low, high = np.percentile(valid, [2, 98])

im = axes[1].imshow(
    np.ma.masked_equal(depth, 0),
    cmap="viridis",
    vmin=low,
    vmax=high
)
axes[1].set_title("Depth Map")

fig.colorbar(im, ax=axes[1])

plt.show()