"""Evaluate revision models (wide-conductor generator, synthetic-mix fine-tuning, continued-DR control) on DeepPCB test
(AP, F1-optimal P/R/F1, R@1FPI, FP, recall by conductor width) and PCB-Defect (AP + bootstrap CI, R@1FPI, FP,
P/R/F1 at the DeepPCB-chosen threshold). Usage: python eval_new.py name [name ...]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_analysis import preds, at_thr, Xte, OBte, Xpd, OBpd
from common import match, pr_metrics
te = np.load(ROOT + 'real/deeppcb_test.npz', allow_pickle=True); T = te['t']
W = []
for t, ob in zip(T, OBte):
    dt = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 5)
    for b in ob: W.append(2 * dt[b[0]:b[1] + 1, b[2]:b[3] + 1].max())
W = np.array(W); edges = [0, 8, 14, 1e9]


def r1fpi(S, Tt, g, nimg):
    o = np.argsort(-S); fp = np.cumsum(~Tt[o]); tp = np.cumsum(Tt[o]); k = np.searchsorted(fp, nimg, 'right') - 1
    return float(tp[k] / g) if k >= 0 else 0.


def boot(P, OB, n=1000, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(n):
        idx = rng.integers(0, len(OB), len(OB)); a.append(pr_metrics(*match([P[i] for i in idx], [OB[i] for i in idx]))['AP'])
    return np.percentile(a, [2.5, 97.5]).tolist()


OUT = ROOT + 'real/runs/rev_new.json'
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for name in sys.argv[1:]:
    P = preds(name, 'test'); S, Tt, g = match(P, OBte); r = pr_metrics(S, Tt, g)
    r['R_at_1FPI'] = r1fpi(S, Tt, g, len(OBte)); r['FP'] = int((~Tt[S >= r['thr']]).sum())
    hit = []
    for p, ob in zip(P, OBte):
        used = np.zeros(len(ob), bool)
        for rr, cc, s in p[p[:, 2] >= r['thr']]:
            h = np.where((~used) & (ob[:, 0] <= rr) & (rr <= ob[:, 1]) & (ob[:, 2] <= cc) & (cc <= ob[:, 3]))[0]
            if len(h): used[h[0]] = True
        hit += list(used)
    hit = np.array(hit); r['recall_by_width'] = [float(hit[(W >= edges[k]) & (W < edges[k + 1])].mean()) for k in range(3)]
    Q = preds(name, 'pd'); S2, T2, g2 = match(Q, OBpd); q = pr_metrics(S2, T2, g2)
    q['R_at_1FPI'] = r1fpi(S2, T2, g2, len(OBpd)); q['FP_oracle'] = int((~T2[S2 >= q['thr']]).sum())
    q['AP_CI95'] = boot(Q, OBpd); q['at_deeppcb_thr'] = at_thr(Q, OBpd, r['thr'])
    res[name] = dict(deeppcb=r, pcbdefect=q)
    print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
