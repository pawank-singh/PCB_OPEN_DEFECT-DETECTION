import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
from common import HeatNet, decode
torch.set_num_threads(1)
d = np.load(ROOT + 'real/deeppcb_test.npz', allow_pickle=True); X, OB = d['x'], list(d['opens'])
res = json.load(open(ROOT + 'real/runs/final_eval.json'))
out = {}
for name in ['pre_dr', 'ft_dr_1000']:
    m = HeatNet(); m.load_state_dict(torch.load(ROOT + f'real/runs/{name}.pt')); m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), 5): P += decode(m(torch.from_numpy(X[i:i + 5, None].astype(np.float32))))
    thr = res[name]['thr']; fps, misses = [], []
    for i, (p, ob) in enumerate(zip(P, OB)):
        used = np.zeros(len(ob), bool)
        for r, c, s in p[p[:, 2] >= thr]:
            h = np.where((~used) & (ob[:, 0] <= r) & (r <= ob[:, 1]) & (ob[:, 2] <= c) & (c <= ob[:, 3]))[0]
            if len(h): used[h[0]] = True
            else: fps.append((s, i, r, c))
        for b in ob[~used]: misses.append((i, (b[0] + b[1]) / 2, (b[2] + b[3]) / 2, b))
    fps.sort(reverse=True); out[name] = dict(fp=len(fps), miss=len(misses))
    rng = np.random.default_rng(0); ms = [misses[k] for k in rng.choice(len(misses), 6, replace=False)]
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.6))
    def crop(i, r, c):
        r0, c0 = int(np.clip(r - 32, 0, 256)), int(np.clip(c - 32, 0, 256)); return 1 - X[i][r0:r0 + 64, c0:c0 + 64], r0, c0
    for a, (s, i, r, c) in zip(ax[0], fps[:6]):
        im, r0, c0 = crop(i, r, c); a.imshow(im, cmap='gray', interpolation='none'); a.plot(c - c0, r - r0, 'x', c='red', ms=12, mew=3)
        for b in d['others'][i]: a.add_patch(plt.Rectangle((b[2] - c0, b[0] - r0), b[3] - b[2], b[1] - b[0], fill=False, ec='orange', ls='--'))
        a.set_xlim(-.5, 63.5); a.set_ylim(63.5, -.5); a.set_title(f'false positive, p={s:.2f}', fontsize=9); a.axis('off')
    for a, (i, r, c, b) in zip(ax[1], ms):
        im, r0, c0 = crop(i, r, c); a.imshow(im, cmap='gray', interpolation='none')
        a.add_patch(plt.Rectangle((b[2] - c0, b[0] - r0), b[3] - b[2], b[1] - b[0], fill=False, ec='lime', lw=2)); a.set_xlim(-.5, 63.5); a.set_ylim(63.5, -.5); a.set_title('missed open', fontsize=9); a.axis('off')
    plt.suptitle(f"{'Zero-shot (synthetic only)' if name == 'pre_dr' else 'Fine-tuned on 1,000 real images'}: top-scoring false positives (top) and random missed opens (bottom); 64x64 crops", fontsize=10)
    plt.tight_layout(); plt.savefig(ROOT + f'real/viz/errors_{name}.png', dpi=80)
print(out)
