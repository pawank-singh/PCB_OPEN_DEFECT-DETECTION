"""Synthetic training crops from the 48x48 open-circuit benchmark.

Plain (no DR): 2x2 tile of circuits, nearest-neighbour upscale x3, random flip/transpose.
DR (domain randomisation): scale x[2, 4.5], any rotation angle, blur + noise + random threshold
(edge roughness, line width), plus distractors that are NOT opens: pads, copper pours, spurious copper,
mouse-bites, pin-holes, short bridges. Distractors are kept away from every open so no label is broken.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np, cv2

TR = np.load(ROOT + 'npz/train.npz')
WIRES = (1 - TR['imgs']).astype(np.uint8)                      # wire = 1
B = TR['boxes'].astype(np.float32)
GAPC = np.stack([(B[:, 0] + B[:, 1] - 1) / 2, (B[:, 2] + B[:, 3] - 1) / 2], 1)  # geometric gap centre (row, col)


def _tile(rng):
    idx = rng.integers(0, len(WIRES), 4)
    canvas = np.zeros((96, 96), np.uint8); cents = []
    for k, i in enumerate(idx):
        r0, c0 = 48 * (k // 2), 48 * (k % 2)
        canvas[r0:r0 + 48, c0:c0 + 48] = WIRES[i]; cents.append(GAPC[i] + [r0, c0])
    return canvas.astype(np.float32), np.array(cents, np.float32)


def _disc(img, r, c, rad, val):
    cv2.circle(img, (int(round(c)), int(round(r))), max(1, int(round(rad))), float(val), -1, lineType=cv2.LINE_AA)


def sample(rng, dr=True, size=160, wide=False):
    img, cents = _tile(rng)
    if not dr:
        s = 3.0; big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        cents = (cents + .5) * s - .5
        if rng.random() < .5: big = big[::-1]; cents[:, 0] = big.shape[0] - 1 - cents[:, 0]
        if rng.random() < .5: big = big[:, ::-1]; cents[:, 1] = big.shape[1] - 1 - cents[:, 1]
        if rng.random() < .5: big = big.T; cents = cents[:, ::-1]
        out = np.ascontiguousarray(big)
    else:
        s = rng.uniform(2, 4.5); big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        cents = (cents + .5) * s - .5; H = big.shape[0]
        ang = rng.uniform(0, 360); M = cv2.getRotationMatrix2D(((H - 1) / 2, (H - 1) / 2), ang, 1.0)
        if rng.random() < .5: big = big[:, ::-1].copy(); cents[:, 1] = H - 1 - cents[:, 1]
        big = cv2.warpAffine(big, M, (H, H), flags=cv2.INTER_LINEAR, borderValue=0)
        xy = np.c_[cents[:, 1], cents[:, 0], np.ones(len(cents))] @ M.T; cents = np.c_[xy[:, 1], xy[:, 0]]
        ww = 2 * s                                                   # nominal wire width in pixels
        far = lambda r, c, rad: np.all(np.hypot(cents[:, 0] - r, cents[:, 1] - c) > rad + ww + 4)
        wire_px = np.argwhere(big > .5); bg_px = np.argwhere(big < .5)
        # pads on wires, pin-holes in some pads
        for _ in range(rng.integers(0, 7)):
            r, c = wire_px[rng.integers(len(wire_px))]; rad = rng.uniform(1.2, 2.5) * ww
            if far(r, c, rad):
                _disc(big, r, c, rad, 1)
                if rng.random() < .3: _disc(big, r, c, rng.uniform(.15, .3) * rad, 0)
        # copper pour (filled polygon) in background
        if rng.random() < .4:
            r, c = bg_px[rng.integers(len(bg_px))]; R = rng.uniform(15, 45)
            th = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(4, 8)))
            pts = np.c_[c + R * np.cos(th), r + R * np.sin(th)].astype(np.int32)
            d = np.min(np.hypot(cents[:, 0, None] - pts[None, :, 1], cents[:, 1, None] - pts[None, :, 0])) if len(cents) else 1e9
            if far(r, c, R) and d > ww + 6: cv2.fillPoly(big, [pts], 1.0)
        # spurious copper specks
        for _ in range(rng.integers(0, 5)):
            r, c = bg_px[rng.integers(len(bg_px))]; rad = rng.uniform(.4, 1.2) * ww
            if far(r, c, rad): _disc(big, r, c, rad, 1)
        # mouse-bites: shallow bites at wire edges (radius < 0.45 wire width, so the wire is not cut)
        edge = np.argwhere((big > .5) & (cv2.erode((big > .5).astype(np.uint8), np.ones((3, 3))) == 0))
        for _ in range(rng.integers(0, 7)):
            if not len(edge): break
            r, c = edge[rng.integers(len(edge))]; rad = rng.uniform(.2, .42) * ww
            if far(r, c, rad): _disc(big, r, c, rad, 0)
        # shorts: thin bridges between nearby wire points
        for _ in range(rng.integers(0, 3)):
            r, c = wire_px[rng.integers(len(wire_px))]; a = rng.uniform(0, 2 * np.pi); L = rng.uniform(6, 20)
            r2, c2 = r + L * np.sin(a), c + L * np.cos(a)
            if far(r, c, L) and far(r2, c2, 2):
                cv2.line(big, (int(c), int(r)), (int(c2), int(r2)), 1.0, max(1, int(rng.uniform(.3, .6) * ww)), cv2.LINE_AA)
        # wide conductors (optional): thick traces 10-30 px wide, some cut fully across by an open
        if wide:
            newc = []
            for _ in range(rng.integers(1, 4)):
                r, c = bg_px[rng.integers(len(bg_px))]; a = rng.uniform(0, np.pi); L = rng.uniform(40, 100); w = rng.uniform(10, 30)
                dr_, dc_ = np.sin(a) * L / 2, np.cos(a) * L / 2
                if not far(r, c, L / 2 + w): continue
                cv2.line(big, (int(c - dc_), int(r - dr_)), (int(c + dc_), int(r + dr_)), 1.0, int(w), cv2.LINE_AA)
                if rng.random() < .6:                                   # open: a narrow cut across the full width
                    t = rng.uniform(-.3, .3); rc, cc = r + 2 * t * dr_, c + 2 * t * dc_; g = rng.uniform(3, 7)
                    pr, pc = np.cos(a) * w, -np.sin(a) * w             # perpendicular, 2x half-width
                    ang2 = rng.uniform(-.35, .35); pr, pc = pr * np.cos(ang2) - pc * np.sin(ang2), pr * np.sin(ang2) + pc * np.cos(ang2)
                    cv2.line(big, (int(cc - pc), int(rc - pr)), (int(cc + pc), int(rc + pr)), 0.0, int(round(g)), cv2.LINE_AA)
                    newc.append([rc, cc])
                elif rng.random() < .5:                                  # not an open: a partial notch
                    rc, cc = r, c; d = rng.uniform(.25, .45) * w
                    _disc(big, rc + np.cos(a) * w / 2, cc - np.sin(a) * w / 2, d, 0)
            if newc: cents = np.r_[cents, np.array(newc, np.float32)] if len(cents) else np.array(newc, np.float32)
        big = cv2.GaussianBlur(big, (0, 0), rng.uniform(.4, 1.2) * s / 3)
        noise = cv2.GaussianBlur(rng.normal(0, 1, big.shape).astype(np.float32), (0, 0), rng.uniform(.5, 1.5))
        big = big + rng.uniform(0, .12) * noise / max(noise.std(), 1e-6)
        out = (big > rng.uniform(.4, .6)).astype(np.float32)
    Hh, Ww = out.shape
    r0 = rng.integers(0, Hh - size + 1); c0 = rng.integers(0, Ww - size + 1)
    crop = out[r0:r0 + size, c0:c0 + size]; c = cents - [r0, c0]
    c = c[(c[:, 0] >= 0) & (c[:, 0] < size) & (c[:, 1] >= 0) & (c[:, 1] < size)]
    return crop.astype(np.float32), c


def batch(rng, n, dr=True, size=160, wide=False):
    xs, cs = zip(*[sample(rng, dr, size, wide) for _ in range(n)])
    return np.stack(xs)[:, None], list(cs)


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, time
    rng = np.random.default_rng(0); t0 = time.time(); X, C = batch(rng, 16, True); print('16 DR crops', time.time() - t0, 's')
    fig, ax = plt.subplots(3, 6, figsize=(16, 8.5))
    for k, a in enumerate(ax.ravel()):
        x, c = sample(rng, dr=k >= 3)
        a.imshow(1 - x, cmap='gray'); a.plot(c[:, 1], c[:, 0], 'o', mfc='none', mec='r', ms=9, mew=1.5); a.axis('off')
        a.set_title('plain' if k < 3 else 'domain-randomised', fontsize=8)
    plt.tight_layout(); plt.savefig(ROOT + 'real/viz/synth_dr.png', dpi=70)
