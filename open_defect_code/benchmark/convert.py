"""Convert one opensN.h5 file into a compact .npz (images as 0/1 uint8)."""
import sys
import h5py
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src, 'r') as f:
    n = int(f['num_images'][()])
    imgs = np.empty((n, 48, 48), np.uint8)
    centers = np.empty((n, 2), np.int16)
    boxes = np.empty((n, 4), np.int16)
    for i in range(n):
        imgs[i] = f[f'img_{i}'][()] > 127          # 1 = white background, 0 = wire
        centers[i] = f[f'center_{i}'][()]
        boxes[i] = f[f'open_{i}'][()]
np.savez(dst, imgs=imgs, centers=centers, boxes=boxes)
print(dst, n)
