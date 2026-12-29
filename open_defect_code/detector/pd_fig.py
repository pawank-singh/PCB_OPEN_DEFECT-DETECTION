import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, numpy as np, torch, cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HeatNet, decode
torch.set_num_threads(2)
R = ROOT + 'pcbdef/data/PCB_Defect/'
d = np.load(ROOT + 'pcbdef/pcbdefect.npz', allow_pickle=True); thr = json.load(open(ROOT + 'pcbdef/pd_eval.json'))['pre_dr']['thr']
coco = json.load(open(R + 'annotation/_annotations.coco.json')); byname = {i['file_name']: i['id'] for i in coco['images']}
anns = {}
for a in coco['annotations']: anns.setdefault(a['image_id'], []).append(a)
m = HeatNet(); m.load_state_dict(torch.load(ROOT + 'real/runs/pre_dr.pt')); m.eval()
rng = np.random.default_rng(4); idx = rng.choice(len(d['x']), 6, replace=False)
fig, ax = plt.subplots(2, 3, figsize=(16, 11))
for a, i in zip(ax.ravel(), idx):
    with torch.no_grad(): p = decode(m(torch.from_numpy(d['x'][i][None, None].astype(np.float32))))[0]
    p = p[p[:, 2] >= thr]; s = d['scale'][i]
    img = cv2.imread(R + 'images/' + d['names'][i])[:, :, ::-1]; a.imshow(img)
    for an in anns[byname[d['names'][i]]]:
        x, y, w, h = an['bbox']; op = an['category_id'] == 3
        a.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec='lime' if op else 'orange', lw=2.5 if op else 1.5, ls='-' if op else '--'))
    a.plot(p[:, 1] / s, p[:, 0] / s, 'o', mfc='none', mec='red', ms=22, mew=2.5); a.axis('off'); a.set_title(d['names'][i], fontsize=10)
fig.suptitle('Synthetic-only detector on PCB-Defect (real etched defects). Green = open, orange dashed = other defect classes, red circle = detection', fontsize=12)
plt.tight_layout(); plt.savefig(ROOT + 'pcbdef/viz/fig_pcbdefect.png', dpi=75)
