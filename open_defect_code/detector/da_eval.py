"""Evaluate the design-aware U-Net (template as second input) against the single-input U-Net on DeepPCB test.
Per model: AP, P/R/F1 at the F1-optimal threshold, R@1FPI, false positives and their attribution, recall by conductor
width, official DeepPCB AP (fixed median box). Pairs: design-aware vs single-input with the same training images, and
pre-trained vs from scratch, by paired image bootstrap (same seeds as rev_analysis). Writes runs/da_eval.json."""
import os, sys, json, pickle, numpy as np, cv2
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from paths import ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import match, pr_metrics
from final_eval import fp_attribution, X, OB, OT
from eval_new_fns import r1fpi
import official_eval as O


def paired_boot(Pa, Pb, OB, n=500, seed=0):       # same as baseline_eval.paired_boot (identical to rev_analysis's)
    A = [match([p], [ob]) for p, ob in zip(Pa, OB)]; Bp = [match([p], [ob]) for p, ob in zip(Pb, OB)]
    ap = lambda per, idx: pr_metrics(np.concatenate([per[i][0] for i in idx]), np.concatenate([per[i][1] for i in idx]).astype(bool),
                                     sum(per[i][2] for i in idx))['AP']
    rng = np.random.default_rng(seed); dd = []
    for _ in range(n):
        idx = rng.integers(0, len(OB), len(OB)); dd.append(ap(A, idx) - ap(Bp, idx))
    dd = np.array(dd); return dict(ci95=np.percentile(dd, [2.5, 97.5]).tolist(), p_le0=float((dd <= 0).mean()))

R = ROOT + 'real/'
d = np.load(R + 'deeppcb_test.npz', allow_pickle=True); Tm = d['t']
W = np.array([2 * cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 5)[b[0]:b[1] + 1, b[2]:b[3] + 1].max()
              for t, ob in zip(Tm, OB) for b in ob]); edges = [0, 8, 14, 1e9]
gts = O.load_gt()[1]; g = np.concatenate(gts); hw, hh = np.median(g[:, 2] - g[:, 0]) / 2, np.median(g[:, 3] - g[:, 1]) / 2
P = lambda n: pickle.load(open(f'{R}preds/{n}_test.pkl', 'rb'))


def width_recall(p_all, thr):
    hit = []
    for p, ob in zip(p_all, OB):
        used = np.zeros(len(ob), bool)
        for r, c, s in p[p[:, 2] >= thr]:
            h = np.where((~used) & (ob[:, 0] <= r) & (r <= ob[:, 1]) & (ob[:, 2] <= c) & (c <= ob[:, 3]))[0]
            if len(h): used[h[0]] = True
        hit += list(used)
    hit = np.array(hit); return [float(hit[(W >= edges[k]) & (W < edges[k + 1])].mean()) for k in range(3)]


def score(n):
    p = P(n); S, T, ng = match(p, OB); r = pr_metrics(S, T, ng); r['R_at_1FPI'] = r1fpi(S, T, ng, len(OB))
    r['fp_total'], r['fp_where'] = fp_attribution(p, r['thr']); r['recall_by_width'] = width_recall(p, r['thr'])
    r['official_AP'] = O.official(O.boxes_points(n, hw, hh), gts)['AP']; return r


RUNS = {'da_pre': 'pre_dr', 'da_scratch_50': 'scratch_50', 'da_ft_50': 'ft_dr_50',
        'da_scratch_1000': 'scratch_1000', 'da_ft_1000': 'ft_dr_1000'}
out = {}
for da, single in RUNS.items():
    if not os.path.exists(f'{R}preds/{da}_test.pkl'): continue
    for n in (da, single):
        if n not in out: out[n] = score(n); print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[n].items()
                                                         if k in ('AP', 'R_at_1FPI', 'fp_total', 'recall_by_width', 'official_AP')}, flush=True)
    out[f'pair:{da}:vs:{single}'] = dict(diff=out[da]['AP'] - out[single]['AP'], **paired_boot(P(da), P(single), OB))
    print('  design-aware - single-input', da, json.dumps(out[f'pair:{da}:vs:{single}']), flush=True)
for n in (50, 1000):
    a, b = f'da_ft_{n}', f'da_scratch_{n}'
    if a in out and b in out:
        out[f'pair:{a}:vs:{b}'] = dict(diff=out[a]['AP'] - out[b]['AP'], **paired_boot(P(a), P(b), OB))
        print('  pre-trained - scratch (design-aware)', n, json.dumps(out[f'pair:{a}:vs:{b}']), flush=True)
out['width_bins'] = dict(edges=edges[:3], n=[int(((W >= edges[k]) & (W < edges[k + 1])).sum()) for k in range(3)])
json.dump(out, open(R + 'runs/da_eval.json', 'w'), indent=1)
