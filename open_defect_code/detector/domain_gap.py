"""Quantitative domain gap between the synthetic training crops and the two real datasets (comment 2).
All images binary, copper = 1, at the scale the detector sees them."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
cv2.setNumThreads(1)


def widths(m):
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dt > 1) & (dt >= cv2.dilate(dt, np.ones((3, 3)))); return 2 * dt[ridge]


def stats(imgs, boxes):
    W, frac, edge, comp, holes = [], [], [], [], []
    for x in imgs:
        m = (x > .5).astype(np.uint8); W.append(widths(m)); frac.append(m.mean())
        per = m - cv2.erode(m, np.ones((3, 3), np.uint8)); edge.append(per.sum() / max(m.sum(), 1))
        n, _ = cv2.connectedComponents(m); comp.append((n - 1) / (m.size / 1e4))
    W = np.concatenate(W)
    osz = [max(b[1] - b[0] + 1, b[3] - b[2] + 1) for bb in boxes for b in bb]
    return dict(width_p5_p50_p95=np.percentile(W, [5, 50, 95]).round(1).tolist(),
                frac_width_gt_12=float((W > 12).mean()), copper_fraction=float(np.mean(frac)),
                edge_to_area=float(np.mean(edge)), components_per_1e4px=float(np.mean(comp)),
                open_box_size_p50=float(np.median(osz)) if osz else None, opens_per_1e5px=float(len(osz) / (sum(x.size for x in imgs) / 1e5)))


if __name__ == '__main__':
    rng = np.random.default_rng(1); out = {}
    for name, dr, wide in [('synthetic_plain', False, False), ('synthetic_dr', True, False), ('synthetic_dr_wide', True, True)]:
        X, C = synth.batch(rng, 400, dr, 160, wide); X = X[:, 0]
        B = [[[r - 3, r + 3, c - 3, c + 3] for r, c in cc] for cc in C]          # 7x7 label box, as in training
        out[name] = stats(X, B)
    te = np.load(ROOT + 'real/deeppcb_test.npz', allow_pickle=True)
    out['deeppcb_test'] = stats(list(te['x']), [list(b) for b in te['opens']])
    pdd = np.load(ROOT + 'pcbdef/pcbdefect.npz', allow_pickle=True)
    out['pcbdefect'] = stats(list(pdd['x']), [list(b) for b in pdd['opens']])
    for k, v in out.items(): print(k, v)
    json.dump(out, open(ROOT + 'real/runs/domain_gap.json', 'w'), indent=1)
