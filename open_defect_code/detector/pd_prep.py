"""PCB-Defect -> binary copper masks at a normalised trace width (median ~7 px, like DeepPCB at 320 px)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, sys, numpy as np, cv2
R = ROOT + 'pcbdef/data/PCB_Defect/'; TARGET_W = 7.0
d = json.load(open(R + 'annotation/_annotations.coco.json'))
anns = {}
for a in d['annotations']: anns.setdefault(a['image_id'], []).append(a)

def copper_mask(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); a = cv2.GaussianBlur(lab[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(a, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)   # copper = higher a* (redder)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m

def trace_width(m):
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ridge = (dt > 1) & (dt >= cv2.dilate(dt, np.ones((3, 3)))); v = dt[ridge]
    return 2 * np.median(v) if len(v) else np.nan

out = dict(x=[], opens=[], others=[], names=[], scale=[], width=[])
for im in d['images']:
    img = cv2.imread(R + 'images/' + im['file_name']); m = copper_mask(img); w = trace_width(m)
    s = TARGET_W / w
    small = (cv2.resize(m.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > .5).astype(np.uint8)
    ob, oth = [], []
    for a in anns.get(im['id'], []):
        x, y, bw, bh = a['bbox']; b = [int(y * s), int(np.ceil((y + bh) * s)), int(x * s), int(np.ceil((x + bw) * s))]
        (ob if a['category_id'] == 3 else oth).append(b + ([a['category_id']] if a['category_id'] != 3 else []))
    out['x'].append(small); out['opens'].append(np.array(ob, int).reshape(-1, 4)); out['others'].append(np.array(oth, int).reshape(-1, 5))
    out['names'].append(im['file_name']); out['scale'].append(s); out['width'].append(w)
np.savez_compressed(ROOT + 'pcbdef/pcbdefect.npz', **{k: np.array(v, dtype=object) for k, v in out.items()})
W = np.array(out['width']); S = np.array([x.shape for x in out['x']])
print('trace width px (orig) q', np.nanpercentile(W, [5, 50, 95]).round(1), 'scaled image size median', np.median(S, 0), 'max', S.max(0))
print('copper fraction', np.mean([x.mean() for x in out['x']]).round(3), 'opens', sum(len(o) for o in out['opens']))
