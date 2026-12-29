"""Shared pieces: heatmap U-Net, focal loss, peak decoding, point-in-box matching."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class HeatNet(nn.Module):
    """Same 9-conv U-Net as the synthetic benchmark model (425,345 parameters); the head is read
    as an independent per-pixel logit (sigmoid), so an image may hold zero, one or many opens."""

    def __init__(self, w=(32, 64, 128)):
        super().__init__(); a, b, c = w
        self.e1 = nn.Sequential(block(1, a), block(a, a)); self.e2 = nn.Sequential(block(a, b), block(b, b))
        self.e3 = nn.Sequential(block(b, c), block(c, c)); self.d2 = block(c + b, b); self.d1 = block(b + a, a)
        self.head = nn.Conv2d(a, 1, 1)
        nn.init.constant_(self.head.bias, -4.6)          # prior p = 0.01, as in CenterNet / RetinaNet

    def forward(self, x):
        x1 = self.e1(x); x2 = self.e2(F.max_pool2d(x1, 2)); x3 = self.e3(F.max_pool2d(x2, 2))
        y = self.d2(torch.cat([F.interpolate(x3, size=x2.shape[-2:]), x2], 1))
        y = self.d1(torch.cat([F.interpolate(y, size=x1.shape[-2:]), x1], 1))
        return self.head(y)                               # (N,1,H,W) logits


def gaussian_targets(shape, centers_list, sigma):
    """centers_list[i] = array (k,2) of (row, col). Returns (N,1,H,W) peak-1 Gaussian maps."""
    N, H, W = len(centers_list), shape[0], shape[1]
    t = np.zeros((N, 1, H, W), np.float32); yy, xx = np.mgrid[0:H, 0:W]
    for i, cs in enumerate(centers_list):
        for r, c in cs:
            r, c = int(round(r)), int(round(c))            # peak on a whole pixel, exactly 1 (CenterNet)
            r, c = min(max(r, 0), H - 1), min(max(c, 0), W - 1)
            t[i, 0] = np.maximum(t[i, 0], np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma ** 2)))
    return torch.from_numpy(t)


def focal_loss(logits, target, alpha=2, beta=4):
    """CenterNet penalty-reduced focal loss, normalised by the number of objects (min 1)."""
    p = logits.sigmoid().clamp(1e-4, 1 - 1e-4); pos = target.eq(1).float()
    pos_l = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_l = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1)


@torch.no_grad()
def decode(logits, k=50, nms=7, thr=0.01):
    """Peaks = local maxima in a nms x nms window. Returns list of arrays (m,3): row, col, score."""
    p = logits.sigmoid(); keep = F.max_pool2d(p, nms, 1, nms // 2).eq(p) & (p > thr)
    out = []
    for i in range(len(p)):
        s = p[i, 0][keep[i, 0]]; idx = keep[i, 0].nonzero()
        o = s.argsort(descending=True)[:k]
        out.append(np.c_[idx[o].numpy(), s[o].numpy()])
    return out


def match(preds, boxes_list):
    """Greedy point-in-box matching per image (highest score first; each box matched once).
    boxes: (k,4) = r0, r1, c0, c1 inclusive. Returns flat arrays score, is_tp and total #GT."""
    S, T, ngt = [], [], 0
    for pr, bx in zip(preds, boxes_list):
        ngt += len(bx); used = np.zeros(len(bx), bool)
        for r, c, s in pr:
            hit = np.where((~used) & (bx[:, 0] <= r) & (r <= bx[:, 1]) & (bx[:, 2] <= c) & (c <= bx[:, 3]))[0]
            if len(hit): used[hit[0]] = True
            S.append(s); T.append(len(hit) > 0)
    return np.array(S), np.array(T, bool), ngt


def pr_metrics(S, T, ngt):
    """AP (all-point interpolation, VOC style) and the F1-optimal operating point."""
    o = np.argsort(-S); tp = np.cumsum(T[o]); fp = np.cumsum(~T[o])
    rec = tp / max(ngt, 1); prec = tp / np.maximum(tp + fp, 1)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[1, prec, 0]
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9); j = int(np.argmax(f1)) if len(f1) else 0
    return dict(AP=ap, F1=float(f1[j]) if len(f1) else 0., P=float(prec[j]) if len(f1) else 0.,
                R=float(rec[j]) if len(f1) else 0., thr=float(S[o][j]) if len(f1) else 1.)
