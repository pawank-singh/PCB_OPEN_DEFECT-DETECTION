"""Evaluate every saved detector on the DeepPCB test split; false-positive attribution; qualitative figure."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, glob, os, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import HeatNet, decode, match, pr_metrics

torch.set_num_threads(2)
d = np.load(ROOT + 'real/deeppcb_test.npz', allow_pickle=True)
X, OB, OT = d['x'], list(d['opens']), list(d['others'])
CLS = {2: 'short', 3: 'mousebite', 4: 'spur', 5: 'spurious copper', 6: 'pin-hole'}


@torch.no_grad()
def predict(path, bs=20):
    m = HeatNet(); m.load_state_dict(torch.load(path)); m.eval(); P = []
    for i in range(0, len(X), bs): P += decode(m(torch.from_numpy(X[i:i + bs, None].astype(np.float32))))
    return P


def fp_attribution(preds, thr):
    """Where do false positives above thr fall: inside another defect class's box, or on clean circuitry?"""
    out = {v: 0 for v in CLS.values()}; out['no defect'] = 0; tot = 0
    for p, ob, ot in zip(preds, OB, OT):
        used = np.zeros(len(ob), bool)
        for r, c, s in p:
            if s < thr: continue
            hit = np.where((~used) & (ob[:, 0] <= r) & (r <= ob[:, 1]) & (ob[:, 2] <= c) & (c <= ob[:, 3]))[0]
            if len(hit): used[hit[0]] = True; continue
            tot += 1; inside = [CLS[b[4]] for b in ot if b[0] - 2 <= r <= b[1] + 2 and b[2] - 2 <= c <= b[3] + 2]
            out[inside[0] if inside else 'no defect'] += 1
    return tot, out


if __name__ == '__main__':
    res = {}
    for path in sorted(glob.glob(ROOT + 'real/runs/*.pt')):
        name = os.path.basename(path)[:-3]; preds = predict(path)
        S, T, ngt = match(preds, OB); r = pr_metrics(S, T, ngt)
        # recall at a fixed budget of 1 false positive per image
        o = np.argsort(-S); fp = np.cumsum(~T[o]); tp = np.cumsum(T[o]); k = np.searchsorted(fp, len(X), 'right') - 1
        r['R_at_1FPI'] = float(tp[k] / ngt) if k >= 0 else 0.
        r['fp_total'], r['fp_where'] = fp_attribution(preds, r['thr'])
        res[name] = r; print(name, json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}), flush=True)
        if name == 'ft_dr_1000': best_preds, best_thr = preds, r['thr']
    json.dump(res, open(ROOT + 'real/runs/final_eval.json', 'w'), indent=1)

    # qualitative: 8 test images, best model, at its F1-optimal threshold
    rng = np.random.default_rng(7); idx = rng.choice(len(X), 8, replace=False)
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.4))
    for a, i in zip(ax.ravel(), idx):
        a.imshow(1 - X[i], cmap='gray', interpolation='none')
        for b in OT[i]: a.add_patch(plt.Rectangle((b[2], b[0]), b[3] - b[2], b[1] - b[0], fill=False, ec='orange', lw=1, ls='--'))
        for b in OB[i]: a.add_patch(plt.Rectangle((b[2], b[0]), b[3] - b[2], b[1] - b[0], fill=False, ec='lime', lw=2))
        p = best_preds[i]; p = p[p[:, 2] >= best_thr]
        a.plot(p[:, 1], p[:, 0], 'x', c='red', ms=10, mew=2.5); a.axis('off'); a.set_title(d['names'][i].split('/')[-1], fontsize=9)
    fig.suptitle('Detector fine-tuned on 1,000 real images. Green = open, orange dashed = other defect classes, red x = detection', fontsize=11)
    plt.tight_layout(); plt.savefig(ROOT + 'real/viz/qualitative.png', dpi=80)
