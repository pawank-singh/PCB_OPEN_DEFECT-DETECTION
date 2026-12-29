"""Load DeepPCB at half resolution (320x320). Copper = 1. Keeps open boxes (class 1) and all other boxes."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np, cv2, os

DP_ROOT = ROOT + 'real/DeepPCB/PCBData'; SCALE = 0.5


def load(split):
    imgs, tmps, opens, others, names = [], [], [], [], []
    for line in open(f'{DP_ROOT}/{split}.txt'):
        im_rel, ann_rel = line.split()
        base = os.path.join(DP_ROOT, im_rel).replace('.jpg', '')
        te = cv2.imread(base + '_test.jpg', 0); tm = cv2.imread(base + '_temp.jpg', 0)
        sz = (int(640 * SCALE), int(640 * SCALE))
        te = (cv2.resize(te, sz, interpolation=cv2.INTER_AREA) < 128).astype(np.uint8)
        tm = (cv2.resize(tm, sz, interpolation=cv2.INTER_AREA) < 128).astype(np.uint8)
        ob, oth = [], []
        for l in open(os.path.join(DP_ROOT, ann_rel)):
            p = l.replace(',', ' ').split()
            if len(p) < 5: continue
            x1, y1, x2, y2, c = map(int, p[:5])
            b = [int(y1 * SCALE), int(np.ceil(y2 * SCALE)), int(x1 * SCALE), int(np.ceil(x2 * SCALE))]  # r0 r1 c0 c1
            (ob if c == 1 else oth).append(b + ([c] if c != 1 else []))
        imgs.append(te); tmps.append(tm); names.append(im_rel)
        opens.append(np.array(ob, int).reshape(-1, 4)); others.append(np.array(oth, int).reshape(-1, 5))
    return dict(x=np.stack(imgs), t=np.stack(tmps), opens=opens, others=others, names=names)


if __name__ == '__main__':
    for s in ['trainval', 'test']:
        d = load(s); np.savez_compressed(ROOT + f'real/deeppcb_{s}.npz', x=d['x'], t=d['t'],
            opens=np.array(d['opens'], dtype=object), others=np.array(d['others'], dtype=object), names=d['names'])
        n_open = sum(len(o) for o in d['opens'])
        print(s, len(d['x']), 'images', n_open, 'opens in', sum(len(o) > 0 for o in d['opens']), 'images',
              'copper frac', d['x'].mean().round(3))
