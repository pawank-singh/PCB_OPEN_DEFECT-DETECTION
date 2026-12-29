"""Reference-based baseline: compare the test image with its defect-free template (privileged information
the CNN never sees). Opens remove copper, so candidates = connected regions of (template copper AND
test background), after a k x k morphological opening that removes alignment noise. Score = region area.
k is chosen on the trainval split; the test split is scored once with that k."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, numpy as np, cv2
from common import match, pr_metrics


def run(split, k):
    d = np.load(ROOT + f'real/deeppcb_{split}.npz', allow_pickle=True)
    preds = []
    for x, t in zip(d['x'], d['t']):
        m = ((t == 1) & (x == 0)).astype(np.uint8)
        if k > 1: m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        preds.append(np.array([(cen[i, 1], cen[i, 0], st[i, cv2.CC_STAT_AREA]) for i in range(1, n)], float).reshape(-1, 3))
    S, T, ngt = match(preds, list(d['opens'])); r = pr_metrics(S, T, ngt)
    r['cand_per_img'] = float(np.mean([len(p) for p in preds])); return r


tune = {k: run('trainval', k) for k in [1, 2, 3, 4, 5]}
for k, r in tune.items(): print('trainval k', k, {a: round(b, 3) for a, b in r.items()})
best = max(tune, key=lambda k: tune[k]['AP']); test = run('test', best)
print('chosen k', best, 'TEST', {a: round(b, 4) for a, b in test.items()})
json.dump(dict(tune=tune, k=best, test=test), open(ROOT + 'real/runs/baseline_template.json', 'w'), indent=1)
