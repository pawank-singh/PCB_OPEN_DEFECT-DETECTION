"""DeepPCB's official box metric (evaluation/script.py, ICDAR-2015 style), reimplemented in Python 3 for the open class.

Rules copied from the official script:
  - boxes are integer x1,y1,x2,y2 in the 640x640 image; area = (x2-x1)*(y2-y1) (Polygon area of the 4 corners);
  - per image, GT boxes are visited in order and each takes the first unused detection (file order) with IoU > 0.33;
    detections are written in descending confidence, so this is confidence-greedy matching;
  - a match counts only if the class agrees: here GT is restricted to class 1 (open) and every detection is 'open';
  - AP = sum over detections sorted by confidence (pooled over images) of precision at each true positive, / #GT
    (non-interpolated, compute_ap in the script);
  - F-score = 2PR/(P+R) over the submitted detections: reported at the score threshold that maximises it.
Detectors without a box output (the heatmap U-Nets) get a fixed box of the median DeepPCB open size around each point.

  python official_eval.py <run> [<run> ...]   -> runs/official_eval.json (merged)
"""
import os, sys, json, zipfile, numpy as np, torch
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from paths import ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2); torch.set_flush_denormal(True)
R = ROOT + 'real/'
GTZIP = R + 'DeepPCB/evaluation/gt.zip'


def load_gt():
    d = np.load(R + 'deeppcb_test.npz', allow_pickle=True); z = zipfile.ZipFile(GTZIP); gt = []
    for nm in d['names']:
        key = os.path.basename(nm).replace('.jpg', '.txt'); rows = []
        for l in z.read(key).decode().split('\n'):
            p = l.replace(',', ' ').split()
            if len(p) >= 5 and int(p[4]) == 1: rows.append([int(v) for v in p[:4]])
        gt.append(np.array(rows, float).reshape(-1, 4))
    return d, gt


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.


def official(dets, gts, thr=None):
    """dets[i]: (k,5) x1,y1,x2,y2,score in 640-px coordinates. Returns AP, and P/R/F at thr (all dets if None)."""
    conf, hit, ngt, ndet = [], [], 0, 0
    for D, G in zip(dets, gts):
        D = D[np.argsort(-D[:, 4])] if len(D) else D
        if thr is not None and len(D): D = D[D[:, 4] >= thr]
        Di = np.trunc(D[:, :4]) if len(D) else D                       # the script casts coordinates to int
        used_g, used_d = np.zeros(len(G), bool), np.zeros(len(D), bool)
        for g in range(len(G)):
            for k in range(len(D)):
                if not used_g[g] and not used_d[k] and iou(Di[k], G[g]) > 0.33: used_g[g] = used_d[k] = True
        conf += list(D[:, 4]) if len(D) else []; hit += list(used_d); ngt += len(G); ndet += len(D)
    conf, hit = np.array(conf), np.array(hit, bool)
    o = np.argsort(-conf, kind='stable'); h = hit[o]; tp = np.cumsum(h)
    ap = float((tp[h] / (np.flatnonzero(h) + 1)).sum() / ngt) if ngt else 0.
    p = hit.sum() / ndet if ndet else 0.; r = hit.sum() / ngt
    return dict(AP=ap, P=float(p), R=float(r), F=float(2 * p * r / (p + r)) if p + r else 0.)


def best_f(dets, gts):
    s = np.unique(np.concatenate([d[:, 4] for d in dets if len(d)]))
    cand = np.quantile(s, np.linspace(0, 1, 101)); best = max((official(dets, gts, t)['F'], t) for t in cand)
    r = official(dets, gts, best[1]); r['thr'] = float(best[1]); return r


# ---------------------------------------------------------------- box predictions (half-res model space -> x2)
def boxes_baseline(run, X):
    import baselines as Bm
    det = run.split('_')[1]; m = Bm.DET[det](); m.load_state_dict(torch.load(f'{R}runs/{run}.pt')); m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 10):
            x = torch.from_numpy(X[i:i + 10].astype(np.float32))[:, None]
            if det == 'yolo':
                from ultralytics.utils.nms import non_max_suppression
                o = m.m(x); o = o[0] if isinstance(o, (list, tuple)) else o
                out += [d[:, :5].numpy() for d in non_max_suppression(o, conf_thres=0.01, iou_thres=0.5, max_det=50)]
            elif det == 'frcnn':
                for o in m.m([xi.expand(3, -1, -1) for xi in x]): out.append(np.c_[o['boxes'].numpy(), o['scores'].numpy()])
            else:
                hm, wh, reg = m(x); p = hm.sigmoid(); keep = torch.nn.functional.max_pool2d(p, 3, 1, 1).eq(p) & (p > 0.01)
                for j in range(len(p)):
                    idx = keep[j, 0].nonzero(); s = p[j, 0][keep[j, 0]]; od = s.argsort(descending=True)[:50]; idx = idx[od]
                    off = reg[j][:, idx[:, 0], idx[:, 1]]; w_ = wh[j][:, idx[:, 0], idx[:, 1]] * 4
                    cx = (idx[:, 1].float() + off[0]) * 4; cy = (idx[:, 0].float() + off[1]) * 4
                    out.append(np.c_[(cx - w_[0] / 2).numpy(), (cy - w_[1] / 2).numpy(), (cx + w_[0] / 2).numpy(),
                                     (cy + w_[1] / 2).numpy(), s[od].numpy()])
    return [np.c_[d[:, :4] * 2, d[:, 4]] if len(d) else np.zeros((0, 5)) for d in out]


def boxes_points(run, half_w, half_h):
    """Heatmap models: cached points (row, col, score) at half resolution -> fixed median-size box."""
    import pickle
    P = pickle.load(open(f'{R}preds/{run}_test.pkl', 'rb'))
    return [np.c_[(p[:, 1] + .5) * 2 - half_w, (p[:, 0] + .5) * 2 - half_h, (p[:, 1] + .5) * 2 + half_w,
                  (p[:, 0] + .5) * 2 + half_h, p[:, 2]] if len(p) else np.zeros((0, 5)) for p in P]


if __name__ == '__main__':
    d, gts = load_gt(); g = np.concatenate(gts); hw, hh = np.median(g[:, 2] - g[:, 0]) / 2, np.median(g[:, 3] - g[:, 1]) / 2
    print(f'test images {len(gts)}, open GT boxes {len(g)}, median box {2*hw:.0f} x {2*hh:.0f} px (640-px image)', flush=True)
    outp = R + 'runs/official_eval.json'; res = json.load(open(outp)) if os.path.exists(outp) else {}
    for run in sys.argv[1:]:
        dets = boxes_baseline(run, d['x']) if run.startswith('b_') else boxes_points(run, hw, hh)
        r = official(dets, gts); r['best_F'] = best_f(dets, gts); r['box'] = 'predicted' if run.startswith('b_') else 'fixed median'
        res[run] = r; json.dump(res, open(outp, 'w'), indent=1)
        print(run, f"official AP {r['AP']:.3f}  best F {r['best_F']['F']:.3f}", flush=True)
