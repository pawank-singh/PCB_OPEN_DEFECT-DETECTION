"""Cross-dataset test on PCB-Defect (real, chemically etched defects). No training on this set."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import sys, json, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HeatNet, decode, match, pr_metrics
torch.set_num_threads(2)
d = np.load(ROOT + 'pcbdef/pcbdefect.npz', allow_pickle=True)
X, OB, OT = list(d['x']), list(d['opens']), list(d['others'])
CLS = {1: 'missing pad', 2: 'mouse-bite', 4: 'short', 5: 'spur', 6: 'spurious copper'}
# local conductor width at each open: 2 x max distance transform of copper in the box grown by 6 px
W = []
for x, ob in zip(X, OB):
    dt = cv2.distanceTransform(x.astype(np.uint8), cv2.DIST_L2, 5)
    for b in ob: W.append(2 * dt[max(b[0] - 6, 0):b[1] + 7, max(b[2] - 6, 0):b[3] + 7].max())
W = np.array(W)

def boot_ap(preds, n=1000, seed=0):
    rng = np.random.default_rng(seed); aps = []
    for _ in range(n):
        idx = rng.integers(0, len(X), len(X)); S, T, g = match([preds[i] for i in idx], [OB[i] for i in idx])
        aps.append(pr_metrics(S, T, g)['AP'])
    return np.percentile(aps, [2.5, 97.5]).tolist()

OUT = ROOT + 'pcbdef/pd_eval_seeds.json' if 's1' in ''.join(sys.argv) else ROOT + 'pcbdef/pd_eval.json'
res = {'width_quartiles': np.percentile(W, [25, 50, 75]).tolist(), 'n_opens': int(len(W)), 'n_images': len(X)}
for name in sys.argv[1:]:
    m = HeatNet(); m.load_state_dict(torch.load(ROOT + f'real/runs/{name}.pt')); m.eval(); P = []
    with torch.no_grad():
        for x in X: P += decode(m(torch.from_numpy(x[None, None].astype(np.float32))))
    S, T, g = match(P, OB); r = pr_metrics(S, T, g)
    o = np.argsort(-S); fp = np.cumsum(~T[o]); tp = np.cumsum(T[o]); k = np.searchsorted(fp, len(X), 'right') - 1
    r['R_at_1FPI'] = float(tp[k] / g) if k >= 0 else 0.
    r['AP_CI95'] = boot_ap(P)
    # per-open hits at F1-optimal threshold; false-positive attribution
    hits, fpw = [], {v: 0 for v in CLS.values()}; fpw['no defect'] = 0
    for p, ob, ot in zip(P, OB, OT):
        used = np.zeros(len(ob), bool)
        for rr, cc, s in p[p[:, 2] >= r['thr']]:
            h = np.where((~used) & (ob[:, 0] <= rr) & (rr <= ob[:, 1]) & (ob[:, 2] <= cc) & (cc <= ob[:, 3]))[0]
            if len(h): used[h[0]] = True; continue
            ins = [CLS[b[4]] for b in ot if b[0] - 2 <= rr <= b[1] + 2 and b[2] - 2 <= cc <= b[3] + 2]
            fpw[ins[0] if ins else 'no defect'] += 1
        hits += list(used)
    hits = np.array(hits); q = np.percentile(W, [33.3, 66.7])
    r['recall_by_width_tercile'] = [float(hits[W < q[0]].mean()), float(hits[(W >= q[0]) & (W < q[1])].mean()), float(hits[W >= q[1]].mean())]
    r['width_tercile_edges'] = q.tolist(); r['fp_where'] = fpw; r['fp_total'] = int(sum(fpw.values()))
    res[name] = r
    print(name, json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items() if a not in ('fp_where',)}), r['fp_where'], flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
