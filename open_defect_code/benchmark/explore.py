import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = [np.load(ROOT + f'npz/opens{k}.npz') for k in range(1, 6)]
imgs = np.concatenate([d['imgs'] for d in D]); C = np.concatenate([d['centers'] for d in D]).astype(int)
B = np.concatenate([d['boxes'] for d in D]).astype(int)
fid = np.concatenate([np.full(len(d['centers']), k + 1) for k, d in enumerate(D)])
N = len(C); print('total', N)

h = B[:, 1] - B[:, 0]; w = B[:, 3] - B[:, 2]
print('box h', np.unique(h, return_counts=True)); print('box w', np.unique(w, return_counts=True))
print('center == box midpoint (floor)?', np.mean(C[:, 0] == (B[:, 0] + B[:, 1]) // 2), np.mean(C[:, 1] == (B[:, 2] + B[:, 3]) // 2))
print('center row range', C[:, 0].min(), C[:, 0].max(), 'col range', C[:, 1].min(), C[:, 1].max())
print('pixel at center is background(1)?', imgs[np.arange(N), C[:, 0], C[:, 1]].mean())

pix = np.zeros((48, 48), int); np.add.at(pix, (C[:, 0], C[:, 1]), 1)
nz = pix[pix > 0]
print('pixel classes used', (pix > 0).sum(), 'of 2304; min/median/max', nz.min(), np.median(nz), nz.max())
reg = (C[:, 0] // 6) * 8 + C[:, 1] // 6
rc = np.bincount(reg, minlength=64)
print('region counts min/median/max', rc.min(), np.median(rc), rc.max(), 'empty', (rc == 0).sum())
print(rc.reshape(8, 8))
# pixel coordinates mod 3 / mod 4 pattern (grid alignment?)
print('row mod 4', np.bincount(C[:, 0] % 4), 'col mod 4', np.bincount(C[:, 1] % 4))
print('row mod 5', np.bincount(C[:, 0] % 5), 'col mod 5', np.bincount(C[:, 1] % 5))

# duplicates
flat = np.packbits(imgs.reshape(N, -1), axis=1)
_, inv, cnt = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
print('unique images', len(cnt), 'duplicated images', (cnt[inv.ravel()] > 1).sum())

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
im = ax[0].imshow(pix, cmap='viridis'); ax[0].set_title('Defect centres per pixel (all 480k)'); plt.colorbar(im, ax=ax[0])
im = ax[1].imshow(rc.reshape(8, 8), cmap='viridis'); ax[1].set_title('Defect centres per 6x6 region'); plt.colorbar(im, ax=ax[1])
for r in range(8):
    for c in range(8):
        ax[1].text(c, r, rc[r * 8 + c], ha='center', va='center', fontsize=6, color='w')
plt.tight_layout(); plt.savefig(ROOT + 'out/class_distribution.png', dpi=110)
np.save(ROOT + 'npz/pix_counts.npy', pix)
