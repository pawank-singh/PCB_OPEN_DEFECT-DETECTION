import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, synth
d = np.load(ROOT + 'npz/test.npz'); I, C = d['imgs'], d['centers']
r = np.load(ROOT + 'real/deeppcb_test.npz', allow_pickle=True)
fig, ax = plt.subplots(2, 4, figsize=(14, 7.4))
for k, i in enumerate([3, 17]):
    a = ax[k, 0]; a.imshow(I[i], cmap='gray', interpolation='none'); a.plot(C[i, 1], C[i, 0], 'o', mfc='none', mec='r', ms=10, mew=2)
    a.set_title('(a) synthetic 48×48 circuit' if k == 0 else '', fontsize=10); a.axis('off')
rng = np.random.default_rng(11)
for k in range(2):
    x, c = synth.sample(rng, dr=False); a = ax[k, 1]; a.imshow(1 - x, cmap='gray'); a.plot(c[:, 1], c[:, 0], 'o', mfc='none', mec='r', ms=10, mew=2); a.axis('off')
    a.set_title('(b) plain pre-training crop' if k == 0 else '', fontsize=10)
    x, c = synth.sample(rng, dr=True)
    while len(c) < 2: x, c = synth.sample(rng, dr=True)
    a = ax[k, 2]; a.imshow(1 - x, cmap='gray'); a.plot(c[:, 1], c[:, 0], 'o', mfc='none', mec='r', ms=10, mew=2); a.axis('off')
    a.set_title('(c) domain-randomised crop' if k == 0 else '', fontsize=10)
for k, i in enumerate([0, 9]):
    ob = r['opens'][i]; b = ob[0]; rc, cc = (b[0] + b[1]) // 2, (b[2] + b[3]) // 2
    r0, c0 = int(np.clip(rc - 80, 0, 160)), int(np.clip(cc - 80, 0, 160))
    a = ax[k, 3]; a.imshow(1 - r['x'][i][r0:r0 + 160, c0:c0 + 160], cmap='gray', interpolation='none')
    for b in ob: a.add_patch(plt.Rectangle((b[2] - c0, b[0] - r0), b[3] - b[2], b[1] - b[0], fill=False, ec='r', lw=2))
    for b in r['others'][i]: a.add_patch(plt.Rectangle((b[2] - c0, b[0] - r0), b[3] - b[2], b[1] - b[0], fill=False, ec='orange', lw=1.2, ls='--'))
    a.set_xlim(0, 160); a.set_ylim(160, 0); a.axis('off'); a.set_title('(d) DeepPCB test crop (320-px scale)' if k == 0 else '', fontsize=10)
fig.text(.5, .01, 'Red: open (circle = training target, box = annotation). Orange dashed: other DeepPCB defect classes (distractors).', ha='center', fontsize=10)
plt.tight_layout(rect=(0, .03, 1, 1)); plt.savefig(ROOT + 'real/viz/fig1_data.png', dpi=110)
