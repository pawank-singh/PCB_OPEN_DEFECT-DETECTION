"""Recall by local conductor width at each open (2 x max distance-transform value of template copper inside the box)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np, torch, cv2, json
from common import HeatNet, decode
torch.set_num_threads(1)
d = np.load(ROOT + 'real/deeppcb_test.npz', allow_pickle=True); X, T, OB = d['x'], d['t'], list(d['opens'])
res = json.load(open(ROOT + 'real/runs/final_eval.json'))
W = []
for t, ob in zip(T, OB):
    dt = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 5)
    for b in ob: W.append(2 * dt[b[0]:b[1] + 1, b[2]:b[3] + 1].max())
W = np.array(W); edges = [0, 8, 14, 1e9]; lab = ['< 8 px', '8-14 px', '>= 14 px']
out = {'width_quantiles': np.percentile(W, [25, 50, 75]).tolist(), 'n_per_bin': [int(((W >= edges[k]) & (W < edges[k + 1])).sum()) for k in range(3)]}
for name in ['pre_dr', 'ft_dr_1000', 'scratch_1000', 'ft_dr_50', 'scratch_50']:
    m = HeatNet(); m.load_state_dict(torch.load(ROOT + f'real/runs/{name}.pt')); m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), 5): P += decode(m(torch.from_numpy(X[i:i + 5, None].astype(np.float32))))
    thr = res[name]['thr']; hit = []
    for p, ob in zip(P, OB):
        used = np.zeros(len(ob), bool)
        for r, c, s in p[p[:, 2] >= thr]:
            h = np.where((~used) & (ob[:, 0] <= r) & (r <= ob[:, 1]) & (ob[:, 2] <= c) & (c <= ob[:, 3]))[0]
            if len(h): used[h[0]] = True
        hit += list(used)
    hit = np.array(hit); out[name] = [float(hit[(W >= edges[k]) & (W < edges[k + 1])].mean()) for k in range(3)]
    print(name, [round(v, 3) for v in out[name]], flush=True)
out['bins'] = lab; print(out['width_quantiles'], out['n_per_bin'])
json.dump(out, open(ROOT + 'real/runs/width_recall.json', 'w'), indent=1)
