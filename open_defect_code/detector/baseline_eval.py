"""Evaluate the baseline detectors and the U-Net side by side with the paper's metrics.
DeepPCB test: AP, F1-optimal P/R/F1, R@1FPI.  PCB-Defect (cross-dataset, never trained on): AP with image-bootstrap
95% CI, R@1FPI, P/R/F1 at the threshold chosen on DeepPCB test.  For every (detector, n) pair: paired image-level
bootstrap of AP(synthetic->real) - AP(real only) on DeepPCB test.  Writes baselines_eval.json and baselines_table.csv."""
import os, sys, json, numpy as np
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from paths import ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_analysis import preds, at_thr, OBte, OBpd
from eval_new_fns import r1fpi
from common import match, pr_metrics


# Fast but identical bootstraps: matching is per image, so each image's (scores, hits, #GT) is computed once and
# resamples only concatenate. Same seeds and draw order as eval_new.boot (n=1000) and rev_analysis.paired_boot (n=500).
def _per_image(P, OB): return [match([p], [ob]) for p, ob in zip(P, OB)]


def _ap(per, idx):
    return pr_metrics(np.concatenate([per[i][0] for i in idx]), np.concatenate([per[i][1] for i in idx]).astype(bool),
                      sum(per[i][2] for i in idx))['AP']


def boot(P, OB, n=1000, seed=0):
    per = _per_image(P, OB); rng = np.random.default_rng(seed)
    return np.percentile([_ap(per, rng.integers(0, len(OB), len(OB))) for _ in range(n)], [2.5, 97.5]).tolist()


def paired_boot(Pa, Pb, OB, n=500, seed=0):
    A, Bp = _per_image(Pa, OB), _per_image(Pb, OB); rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        idx = rng.integers(0, len(OB), len(OB)); d.append(_ap(A, idx) - _ap(Bp, idx))
    d = np.array(d); return dict(ci95=np.percentile(d, [2.5, 97.5]).tolist(), p_le0=float((d <= 0).mean()))

R = ROOT + 'real/runs/'
DETS = {'U-Net (ours)': dict(pre='pre_dr', scratch='scratch_{n}', ft='ft_dr_{n}'),
        'YOLOv8n': dict(pre='b_yolo_pre', scratch='b_yolo_scratch_{n}', ft='b_yolo_ft_{n}'),
        'CenterNet-R18': dict(pre='b_centernet_pre', scratch='b_centernet_scratch_{n}', ft='b_centernet_ft_{n}'),
        'Faster R-CNN-R18-FPN': dict(pre='b_frcnn_pre', scratch='b_frcnn_scratch_{n}', ft='b_frcnn_ft_{n}')}
NS = [10, 50, 1000]
RUNS = [(10, ''), (10, '_s1'), (10, '_s2'), (50, ''), (50, '_s1'), (1000, '')]   # (n, seed suffix), as for the U-Net
have = lambda name: os.path.exists(f'{ROOT}real/preds/{name}_pd.pkl') or os.path.exists(f'{R}{name}.pt')


def score(name):
    P = preds(name, 'test'); S, T, g = match(P, OBte); r = pr_metrics(S, T, g); r['R_at_1FPI'] = r1fpi(S, T, g, len(OBte))
    Q = preds(name, 'pd'); S2, T2, g2 = match(Q, OBpd); q = pr_metrics(S2, T2, g2)
    q['R_at_1FPI'] = r1fpi(S2, T2, g2, len(OBpd)); q['AP_CI95'] = boot(Q, OBpd); q['at_deeppcb_thr'] = at_thr(Q, OBpd, r['thr'])
    return dict(deeppcb=r, pcbdefect=q)


out, rows = {}, []
for det, nm in DETS.items():
    regimes = [('synthetic only', 0, 0, nm['pre'])] + [(reg, n, int(sf[2:] or 0), nm[k].format(n=n) + sf) for n, sf in RUNS
                                                        for reg, k in (('real only', 'scratch'), ('synthetic -> real', 'ft'))]
    for reg, n, seed, name in regimes:
        if not have(name): continue
        r = score(name); out[name] = dict(detector=det, regime=reg, n_real=n, seed=seed, **r)
        rows.append([det, reg, n, seed, r['deeppcb']['AP'], r['deeppcb']['F1'], r['deeppcb']['R_at_1FPI'], r['pcbdefect']['AP'],
                     *r['pcbdefect']['AP_CI95'], r['pcbdefect']['R_at_1FPI'], r['pcbdefect']['at_deeppcb_thr']['F1']])
        print(det, reg, n, f"DeepPCB AP {r['deeppcb']['AP']:.3f} | PCB-Defect AP {r['pcbdefect']['AP']:.3f}", flush=True)
    for n, sf in RUNS:
        a, b = nm['ft'].format(n=n) + sf, nm['scratch'].format(n=n) + sf
        if have(a) and have(b):
            Pa, Pb = preds(a, 'test'), preds(b, 'test')
            d = pr_metrics(*match(Pa, OBte))['AP'] - pr_metrics(*match(Pb, OBte))['AP']
            out[f'pair:{det}:{n}{sf}'] = dict(detector=det, n_real=n, seed=int(sf[2:] or 0), diff=d, **paired_boot(Pa, Pb, OBte))
            print('  pair', det, n, sf, json.dumps(out[f'pair:{det}:{n}{sf}']), flush=True)
json.dump(out, open(R + 'baselines_eval.json', 'w'), indent=1)
import csv
with open(R + 'baselines_table.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['detector', 'regime', 'n_real', 'seed', 'deeppcb_AP', 'deeppcb_F1', 'deeppcb_R_at_1FPI', 'pcbdefect_AP',
                                   'pcbdefect_AP_lo', 'pcbdefect_AP_hi', 'pcbdefect_R_at_1FPI', 'pcbdefect_F1_at_deeppcb_thr'])
    for r in rows: w.writerow([*r[:4]] + [round(v, 4) for v in r[4:]])
