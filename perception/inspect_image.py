from pathlib import Path

import cv2
import matplotlib.pyplot as plt

image_path = next(
    Path("data/m18k/train/images").glob("*.jpg")
)

image = cv2.imread(str(image_path))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Image shape:", image.shape)
print("First pixel:", image[0, 0])
print("Data type:", image.dtype)

plt.imshow(image)
plt.show()