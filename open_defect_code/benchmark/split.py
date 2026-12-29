"""Deduplicate images and split 80/10/10 by unique image, so no copy of a test image is ever trained on."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np

D = [np.load(ROOT + f'npz/opens{k}.npz') for k in range(1, 6)]
imgs = np.concatenate([d['imgs'] for d in D]); C = np.concatenate([d['centers'] for d in D])
B = np.concatenate([d['boxes'] for d in D]); uid = np.load(ROOT + 'npz/uid.npy')
_, first = np.unique(uid, return_index=True)            # one copy of each unique image
rng = np.random.default_rng(0); first = rng.permutation(first)
n = len(first); ntr, nva = int(.8 * n), int(.1 * n)
parts = {'train': first[:ntr], 'val': first[ntr:ntr + nva], 'test': first[ntr + nva:]}
for k, idx in parts.items():
    np.savez(ROOT + f'npz/{k}.npz', imgs=imgs[idx], centers=C[idx], boxes=B[idx], src=idx)
    reg = (C[idx, 0] // 6) * 8 + C[idx, 1] // 6
    print(k, len(idx), 'regions present', (np.bincount(reg, minlength=64) > 0).sum())
