"""Paired synthetic crops (test image, defect-free template) for the design-aware detector.

Same generator as synth.sample (DR branch), with a second image that shows the intended layout:
  - template wires = benchmark wires with every gap healed (5x5 closing inside the gap box; reconnects 100% of
    2,000 checked gaps, exactly one wire component removed each);
  - design features (pads, copper pours, wide conductors) are drawn in both images;
  - defects and defect-like distractors (opens, pin-holes, spurious copper, mouse-bites, shorts, notches, cuts)
    only in the test image;
  - blur, noise and binarisation threshold drawn independently per image, and the template offset by up to
    +-1 px (registration error).
Returns crops of shape (2, size, size): channel 0 test, channel 1 template.
"""
import numpy as np, cv2
from synth import WIRES, B, GAPC, _disc

BI = B.astype(int)


def _heal(img, b, k=5, pad=2):
    r0, r1, c0, c1 = b; R0, R1, C0, C1 = max(r0 - pad, 0), min(r1 + pad, 48), max(c0 - pad, 0), min(c1 + pad, 48)
    cl = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    out = img.copy(); out[R0:R1, C0:C1] = np.maximum(img[R0:R1, C0:C1], cl[R0:R1, C0:C1]); return out


def _tile2(rng):
    idx = rng.integers(0, len(WIRES), 4)
    a = np.zeros((96, 96), np.uint8); t = np.zeros((96, 96), np.uint8); cents = []
    for k, i in enumerate(idx):
        r0, c0 = 48 * (k // 2), 48 * (k % 2)
        a[r0:r0 + 48, c0:c0 + 48] = WIRES[i]; t[r0:r0 + 48, c0:c0 + 48] = _heal(WIRES[i], BI[i]); cents.append(GAPC[i] + [r0, c0])
    return a.astype(np.float32), t.astype(np.float32), np.array(cents, np.float32)


def _image(rng, big, s):
    big = cv2.GaussianBlur(big, (0, 0), rng.uniform(.4, 1.2) * s / 3)
    noise = cv2.GaussianBlur(rng.normal(0, 1, big.shape).astype(np.float32), (0, 0), rng.uniform(.5, 1.5))
    big = big + rng.uniform(0, .12) * noise / max(noise.std(), 1e-6)
    return (big > rng.uniform(.4, .6)).astype(np.float32)


def sample(rng, size=160, wide=False):
    img, tpl, cents = _tile2(rng)
    s = rng.uniform(2, 4.5); H = int(round(96 * s))
    big = cv2.resize(img, (H, H), interpolation=cv2.INTER_NEAREST); bt = cv2.resize(tpl, (H, H), interpolation=cv2.INTER_NEAREST)
    cents = (cents + .5) * s - .5
    ang = rng.uniform(0, 360); M = cv2.getRotationMatrix2D(((H - 1) / 2, (H - 1) / 2), ang, 1.0)
    if rng.random() < .5: big = big[:, ::-1].copy(); bt = bt[:, ::-1].copy(); cents[:, 1] = H - 1 - cents[:, 1]
    big = cv2.warpAffine(big, M, (H, H), flags=cv2.INTER_LINEAR, borderValue=0)
    bt = cv2.warpAffine(bt, M, (H, H), flags=cv2.INTER_LINEAR, borderValue=0)
    xy = np.c_[cents[:, 1], cents[:, 0], np.ones(len(cents))] @ M.T; cents = np.c_[xy[:, 1], xy[:, 0]]
    ww = 2 * s
    far = lambda r, c, rad: np.all(np.hypot(cents[:, 0] - r, cents[:, 1] - c) > rad + ww + 4)
    wire_px = np.argwhere(big > .5); bg_px = np.argwhere(big < .5)
    for _ in range(rng.integers(0, 7)):                                   # pads: design (both); pin-holes: defect (test)
        r, c = wire_px[rng.integers(len(wire_px))]; rad = rng.uniform(1.2, 2.5) * ww
        if far(r, c, rad):
            _disc(big, r, c, rad, 1); _disc(bt, r, c, rad, 1)
            if rng.random() < .3: _disc(big, r, c, rng.uniform(.15, .3) * rad, 0)
    if rng.random() < .4:                                                 # copper pour: design (both)
        r, c = bg_px[rng.integers(len(bg_px))]; R = rng.uniform(15, 45)
        th = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(4, 8)))
        pts = np.c_[c + R * np.cos(th), r + R * np.sin(th)].astype(np.int32)
        d = np.min(np.hypot(cents[:, 0, None] - pts[None, :, 1], cents[:, 1, None] - pts[None, :, 0])) if len(cents) else 1e9
        if far(r, c, R) and d > ww + 6: cv2.fillPoly(big, [pts], 1.0); cv2.fillPoly(bt, [pts], 1.0)
    for _ in range(rng.integers(0, 5)):                                   # spurious copper: defect (test)
        r, c = bg_px[rng.integers(len(bg_px))]; rad = rng.uniform(.4, 1.2) * ww
        if far(r, c, rad): _disc(big, r, c, rad, 1)
    edge = np.argwhere((big > .5) & (cv2.erode((big > .5).astype(np.uint8), np.ones((3, 3))) == 0))
    for _ in range(rng.integers(0, 7)):                                   # mouse-bites: defect (test)
        if not len(edge): break
        r, c = edge[rng.integers(len(edge))]; rad = rng.uniform(.2, .42) * ww
        if far(r, c, rad): _disc(big, r, c, rad, 0)
    for _ in range(rng.integers(0, 3)):                                   # shorts: defect (test)
        r, c = wire_px[rng.integers(len(wire_px))]; a = rng.uniform(0, 2 * np.pi); L = rng.uniform(6, 20)
        r2, c2 = r + L * np.sin(a), c + L * np.cos(a)
        if far(r, c, L) and far(r2, c2, 2):
            cv2.line(big, (int(c), int(r)), (int(c2), int(r2)), 1.0, max(1, int(rng.uniform(.3, .6) * ww)), cv2.LINE_AA)
    if wide:                                                              # wide conductors: design; cuts/notches: test
        newc = []
        for _ in range(rng.integers(1, 4)):
            r, c = bg_px[rng.integers(len(bg_px))]; a = rng.uniform(0, np.pi); L = rng.uniform(40, 100); w = rng.uniform(10, 30)
            dr_, dc_ = np.sin(a) * L / 2, np.cos(a) * L / 2
            if not far(r, c, L / 2 + w): continue
            for im in (big, bt): cv2.line(im, (int(c - dc_), int(r - dr_)), (int(c + dc_), int(r + dr_)), 1.0, int(w), cv2.LINE_AA)
            if rng.random() < .6:
                t = rng.uniform(-.3, .3); rc, cc = r + 2 * t * dr_, c + 2 * t * dc_; g = rng.uniform(3, 7)
                pr, pc = np.cos(a) * w, -np.sin(a) * w
                ang2 = rng.uniform(-.35, .35); pr, pc = pr * np.cos(ang2) - pc * np.sin(ang2), pr * np.sin(ang2) + pc * np.cos(ang2)
                cv2.line(big, (int(cc - pc), int(rc - pr)), (int(cc + pc), int(rc + pr)), 0.0, int(round(g)), cv2.LINE_AA)
                newc.append([rc, cc])
            elif rng.random() < .5:
                d = rng.uniform(.25, .45) * w; _disc(big, r + np.cos(a) * w / 2, c - np.sin(a) * w / 2, d, 0)
        if newc: cents = np.r_[cents, np.array(newc, np.float32)] if len(cents) else np.array(newc, np.float32)
    out, tout = _image(rng, big, s), _image(rng, bt, s)
    r0 = rng.integers(1, H - size); c0 = rng.integers(1, H - size); dr, dc = rng.integers(-1, 2, 2)
    crop = np.stack([out[r0:r0 + size, c0:c0 + size], tout[r0 + dr:r0 + dr + size, c0 + dc:c0 + dc + size]])
    c = cents - [r0, c0]; c = c[(c[:, 0] >= 0) & (c[:, 0] < size) & (c[:, 1] >= 0) & (c[:, 1] < size)]
    return crop.astype(np.float32), c


def batch(rng, n, size=160, wide=False):
    xs, cs = zip(*[sample(rng, size, wide) for _ in range(n)])
    return np.stack(xs), list(cs)
