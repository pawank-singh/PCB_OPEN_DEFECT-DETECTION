"""Scaling ablation using each dataset's MAIN preprocessing pipeline exactly (single resampling):
  PCB-Defect: CIELAB a* Otsu + 5x5 opening at full resolution -> resize mask (INTER_AREA, >0.5)   [as pd_prep.py]
  DeepPCB:    resize grey image (INTER_AREA) -> threshold <128                                    [as real.py]
plus one extra DeepPCB row that binarises before resizing. Streams images; tiles only very large inputs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, os, sys, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HeatNet, decode, match, pr_metrics
torch.set_num_threads(2)

def trace_width(m):
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dt > 1) & (dt >= cv2.dilate(dt, np.ones((3, 3)))); v = dt[ridge]
    return 2 * np.median(v) if len(v) else np.nan

def fwd(model, x, T=1024, pad=64):
    if x.shape[0] * x.shape[1] <= 1400 * 1400:                       # same as main experiments: whole image
        return model(torch.from_numpy(x[None, None].astype(np.float32)))
    H, W = x.shape; out = np.zeros((H, W), np.float32)                # pad (64) > receptive field: identical to untiled
    for r0 in range(0, H, T):
        for c0 in range(0, W, T):
            a0, b0, a1, b1 = max(r0 - pad, 0), max(c0 - pad, 0), min(r0 + T + pad, H), min(c0 + T + pad, W)
            y = model(torch.from_numpy(x[None, None, a0:a1, b0:b1].astype(np.float32)))[0, 0].numpy()
            out[r0:min(r0 + T, H), c0:min(c0 + T, W)] = y[r0 - a0:r0 - a0 + min(T, H - r0), c0 - b0:c0 - b0 + min(T, W - c0)]
    return torch.from_numpy(out)[None, None]

def box(ob, s):
    return np.array([[int(b[0] * s), int(np.ceil(b[1] * s)), int(b[2] * s), int(np.ceil(b[3] * s))] for b in ob], int).reshape(-1, 4)

models = {}
for n in ['pre_dr', 'pre_plain']:
    mm = HeatNet(); mm.load_state_dict(torch.load(ROOT + f'real/runs/{n}.pt')); mm.eval(); models[n] = mm
PLAIN_CFGS = {'per_image_target7', 'fixed_global_target7', 'fixed_half_main', 'fixed_half_binarise_first'}

def run(name, items, configs):
    """items: generator of (prepare(scale, cfg) -> (x, boxes), width). configs: {cfg: f(width)->scale}."""
    preds = {(c, m): ([], []) for c in configs for m in models if m == 'pre_dr' or c in PLAIN_CFGS}
    widths = []
    with torch.no_grad():
        for prep, w in items:
            widths.append(w)
            for c, f in configs.items():
                x, b = prep(f(w), c)
                for m in models:
                    if (c, m) not in preds: continue
                    preds[(c, m)][0].extend(decode(fwd(models[m], x))); preds[(c, m)][1].append(b)
    res = {}
    for (c, m), (P, B) in preds.items():
        S, T, g = match(P, B); r = pr_metrics(S, T, g)
        o = np.argsort(-S); fp = np.cumsum(~T[o]); tp = np.cumsum(T[o]); k = np.searchsorted(fp, len(B), 'right') - 1
        r['R_at_1FPI'] = float(tp[k] / g) if k >= 0 else 0.
        res[f'{name}/{c}/{m}'] = {a: round(v, 4) for a, v in r.items()}; print(name, c, m, res[f'{name}/{c}/{m}'], flush=True)
    return res, np.array(widths)

# ---------------- PCB-Defect ----------------
R = ROOT + 'pcbdef/data/PCB_Defect/'
coco = json.load(open(R + 'annotation/_annotations.coco.json')); anns = {}
for a in coco['annotations']: anns.setdefault(a['image_id'], []).append(a)
pd_w = np.load(ROOT + 'pcbdef/pcbdefect.npz', allow_pickle=True)['width'].astype(float)   # widths from pd_prep
G_PD = 7 / np.nanmedian(pd_w)

def pd_items():
    for im in coco['images']:
        img = cv2.imread(R + 'images/' + im['file_name']); lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        _, m = cv2.threshold(cv2.GaussianBlur(lab[:, :, 1], (5, 5), 0), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); w = trace_width(m)
        ob = [[a['bbox'][1], a['bbox'][1] + a['bbox'][3], a['bbox'][0], a['bbox'][0] + a['bbox'][2]] for a in anns.get(im['id'], []) if a['category_id'] == 3]
        mf = m.astype(np.float32); del img, lab
        def prep(s, c, mf=mf, ob=ob):
            return (cv2.resize(mf, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > .5).astype(np.uint8), box(ob, s)
        yield prep, w

pd_cfgs = {f'per_image_target{t}': (lambda w, t=t: t / w) for t in [5, 7, 9, 11]}
pd_cfgs['fixed_global_target7'] = lambda w: G_PD
out = {}
r, W = run('pcbdefect', pd_items(), pd_cfgs); out.update(r); out['pcbdefect_width_px'] = np.nanpercentile(W, [5, 25, 50, 75, 95]).round(2).tolist()
json.dump(out, open(ROOT + 'pcbdef/norm_study2.json', 'w'), indent=1)

# ---------------- DeepPCB test split ----------------
DP_ROOT = ROOT + 'real/DeepPCB/PCBData'
lines = [l.split() for l in open(f'{DP_ROOT}/test.txt')]
dp_w = []
for im_rel, _ in lines:
    g = cv2.imread(os.path.join(DP_ROOT, im_rel).replace('.jpg', '') + '_test.jpg', 0); dp_w.append(trace_width((g < 128).astype(np.uint8)))
G_DP = 7 / np.nanmedian(dp_w)

def dp_items():
    for (im_rel, ann_rel), w in zip(lines, dp_w):
        g = cv2.imread(os.path.join(DP_ROOT, im_rel).replace('.jpg', '') + '_test.jpg', 0); ob = []
        for l in open(os.path.join(DP_ROOT, ann_rel)):
            p = l.replace(',', ' ').split()
            if len(p) >= 5 and int(p[4]) == 1: x1, y1, x2, y2 = map(int, p[:4]); ob.append([y1, y2, x1, x2])
        def prep(s, c, g=g, ob=ob):
            if c == 'fixed_half_binarise_first':
                x = (cv2.resize((g < 128).astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > .5).astype(np.uint8)
            else:
                x = (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) < 128).astype(np.uint8)
            return x, box(ob, s)
        yield prep, w

dp_cfgs = {f'per_image_target{t}': (lambda w, t=t: t / w) for t in [5, 7, 9, 11]}
dp_cfgs['fixed_global_target7'] = lambda w: G_DP
dp_cfgs['fixed_half_main'] = lambda w: 0.5
dp_cfgs['fixed_half_binarise_first'] = lambda w: 0.5
r, W = run('deeppcb', dp_items(), dp_cfgs); out.update(r); out['deeppcb_width_px'] = np.nanpercentile(W, [5, 25, 50, 75, 95]).round(2).tolist()
json.dump(out, open(ROOT + 'pcbdef/norm_study2.json', 'w'), indent=1)
print('widths', out['pcbdefect_width_px'], out['deeppcb_width_px'])
