"""Standard detectors trained under exactly the U-Net's protocol: same synthetic generator (DR), same real
DeepPCB subsets (same seed -> same images), same crop size, batch size, augmentation (flips, transpose,
random 160 crop), step counts, AdamW + one-cycle schedule. All models start from random weights, like the U-Net.

  pre-train (synthetic only):   python baselines.py <det> pre <steps> <out>
  real-only / fine-tune:        python baselines.py <det> ft <n_real> <init.pt|scratch> <steps> <out> [seed]
  det = yolo (YOLOv8n, ultralytics) | frcnn (Faster R-CNN, ResNet-18-FPN, torchvision) | centernet (CenterNet, ResNet-18)

Evaluation is the paper's: each detection becomes one point (its box centre) with its score, matched by
point-in-box. Predictions for DeepPCB test and PCB-Defect are cached in $OPEN_DEFECT_ROOT/real/preds/.
"""
import os, sys, time, json, math, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from paths import ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import match, pr_metrics, focal_loss
import synth

torch.set_num_threads(2); torch.set_flush_denormal(True)   # denormal floats slow CPU convolutions many-fold
BS = 16; CROP = 160; SYN_BOX = 20.0     # synthetic box side = median DeepPCB open box (19x21 px)
R = ROOT + 'real/'


# ---------------------------------------------------------------- data (boxes are y1, x1, y2, x2, half-open pixels)
def load_real(split):
    d = np.load(f'{R}deeppcb_{split}.npz', allow_pickle=True)
    return d['x'], list(d['opens'])


def real_batch(rng, X, OB, n, size=CROP):
    """Same random draws and transforms as train_hm.real_batch, carrying boxes instead of centres."""
    xs, bs = [], []
    for _ in range(n):
        i = rng.integers(len(X)); x = X[i].astype(np.float32); b = OB[i].astype(np.float32)
        b = np.c_[b[:, 0], b[:, 2], b[:, 1] + 1, b[:, 3] + 1] if len(b) else np.zeros((0, 4), np.float32)
        H = x.shape[0]
        if rng.random() < .5: x = x[::-1]; b = np.c_[H - b[:, 2], b[:, 1], H - b[:, 0], b[:, 3]]
        if rng.random() < .5: x = x[:, ::-1]; b = np.c_[b[:, 0], H - b[:, 3], b[:, 2], H - b[:, 1]]
        if rng.random() < .5: x = x.T; b = b[:, [1, 0, 3, 2]]
        r0, c0 = rng.integers(0, H - size + 1, 2); b = b - [r0, c0, r0, c0]
        cy, cx = (b[:, 0] + b[:, 2]) / 2 - .5, (b[:, 1] + b[:, 3]) / 2 - .5          # same centre rule as the U-Net
        b = b[(cy >= 0) & (cy < size) & (cx >= 0) & (cx < size)].clip(0, size)
        xs.append(np.ascontiguousarray(x[r0:r0 + size, c0:c0 + size])); bs.append(b.astype(np.float32))
    return np.stack(xs)[:, None], bs


def synth_batch(rng, n, size=CROP):
    X, C = synth.batch(rng, n, True, size); h = SYN_BOX / 2
    B = [(np.c_[c[:, 0] + .5 - h, c[:, 1] + .5 - h, c[:, 0] + .5 + h, c[:, 1] + .5 + h].clip(0, size)
          if len(c) else np.zeros((0, 4))).astype(np.float32) for c in C]
    return X, B


# ---------------------------------------------------------------- detectors
class YOLO(nn.Module):
    def __init__(self):
        super().__init__()
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import DEFAULT_CFG
        self.m = DetectionModel('yolov8n.yaml', ch=1, nc=1, verbose=False); self.m.args = get_cfg(DEFAULT_CFG)

    def loss(self, x, boxes):
        N, _, H, W = x.shape; bi, bb = [], []
        for i, b in enumerate(boxes):
            if len(b):
                bi.append(np.full(len(b), i)); y1, x1, y2, x2 = b.T
                bb.append(np.c_[(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H])
        bi = torch.from_numpy(np.concatenate(bi) if bi else np.zeros(0)).float()
        bb = torch.from_numpy(np.concatenate(bb) if bb else np.zeros((0, 4))).float()
        batch = dict(img=x, batch_idx=bi, cls=torch.zeros(len(bi), 1), bboxes=bb)
        l, _ = self.m.loss(batch)
        return l.sum()

    @torch.no_grad()
    def predict(self, x):
        from ultralytics.utils.nms import non_max_suppression
        out = self.m(x); out = out[0] if isinstance(out, (list, tuple)) else out
        dets = non_max_suppression(out, conf_thres=0.01, iou_thres=0.5, max_det=50)
        return [np.c_[(d[:, 1] + d[:, 3]).numpy() / 2 - .5, (d[:, 0] + d[:, 2]).numpy() / 2 - .5, d[:, 4].numpy()] for d in dets]


class FRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        from torchvision.models.detection.faster_rcnn import TwoMLPHead, FastRCNNPredictor
        from torchvision.ops import MultiScaleRoIAlign
        # ResNet-18-FPN, levels at strides 8/16/32 (+pool) and a 512-d box head: 3.9 s/step on 2 CPU cores
        # versus 9.9 s/step for the stride-4..32 / 1024-d default (opens are ~20 px, so stride 8 suffices).
        bb = resnet_fpn_backbone(backbone_name='resnet18', weights=None, trainable_layers=5, norm_layer=nn.BatchNorm2d,
                                 returned_layers=[2, 3, 4])
        ag = AnchorGenerator(sizes=((16,), (32,), (64,), (128,)), aspect_ratios=((0.5, 1.0, 2.0),) * 4)
        self.m = FasterRCNN(bb, num_classes=None, rpn_anchor_generator=ag, min_size=160, max_size=2000,
                            image_mean=[0., 0., 0.], image_std=[1., 1., 1.], box_batch_size_per_image=128,
                            box_detections_per_img=50, box_score_thresh=0.01, box_nms_thresh=0.5,
                            rpn_pre_nms_top_n_train=1000, rpn_post_nms_top_n_train=500,
                            box_roi_pool=MultiScaleRoIAlign(['0', '1', '2'], 7, 2), box_head=TwoMLPHead(256 * 49, 512),
                            box_predictor=FastRCNNPredictor(512, 2))
        self.m.transform.resize = lambda image, target=None: (image, target)     # keep native pixels (no rescaling)

    def loss(self, x, boxes):
        imgs = [xi.expand(3, -1, -1) for xi in x]
        tg = [dict(boxes=torch.from_numpy(b[:, [1, 0, 3, 2]]).float().reshape(-1, 4),
                   labels=torch.ones(len(b), dtype=torch.int64)) for b in boxes]
        return sum(self.m(imgs, tg).values())

    @torch.no_grad()
    def predict(self, x):
        out = self.m([xi.expand(3, -1, -1) for xi in x])
        return [np.c_[(o['boxes'][:, 1] + o['boxes'][:, 3]).numpy() / 2 - .5, (o['boxes'][:, 0] + o['boxes'][:, 2]).numpy() / 2 - .5,
                      o['scores'].numpy()] for o in out]


def gaussian_radius(h, w, min_overlap=0.7):                     # CenterNet (Zhou et al., 2019), from CornerNet
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap); r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h; r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


class CenterNet(nn.Module):
    """CenterNet 'msra_resnet' variant: ResNet-18, three 4x4 deconvolutions to stride 4, heads for
    heatmap / size / offset (Zhou et al., 2019). Single input channel."""

    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=None)
        r.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        L, cin = [], 512
        for c in (256, 128, 64):
            L += [nn.ConvTranspose2d(cin, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]; cin = c
        self.up = nn.Sequential(*L)
        head = lambda k: nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, k, 1))
        self.hm, self.wh, self.reg = head(1), head(2), head(2); nn.init.constant_(self.hm[-1].bias, -2.19)

    def forward(self, x):
        y = self.up(self.backbone(x)); return self.hm(y), self.wh(y), self.reg(y)

    def loss(self, x, boxes):
        hm, wh, reg = self(x); N, _, h, w = hm.shape; t = np.zeros((N, 1, h, w), np.float32)
        yy, xx = np.mgrid[0:h, 0:w]; ind, twh, treg = [], [], []
        for i, b in enumerate(boxes):
            for y1, x1, y2, x2 in b / 4.0:
                cy, cx = (y1 + y2) / 2, (x1 + x2) / 2; iy, ix = min(int(cy), h - 1), min(int(cx), w - 1)
                rad = max(0, int(gaussian_radius(math.ceil(y2 - y1), math.ceil(x2 - x1)))); s = (2 * rad + 1) / 6
                t[i, 0] = np.maximum(t[i, 0], np.exp(-((yy - iy) ** 2 + (xx - ix) ** 2) / (2 * s * s)))
                ind.append((i, iy, ix)); twh.append((x2 - x1, y2 - y1)); treg.append((cx - ix, cy - iy))
        l = focal_loss(hm, torch.from_numpy(t))
        if ind:
            I = torch.tensor(ind); pw = wh[I[:, 0], :, I[:, 1], I[:, 2]]; pr = reg[I[:, 0], :, I[:, 1], I[:, 2]]
            l = l + 0.1 * F.l1_loss(pw, torch.tensor(twh).float()) + F.l1_loss(pr, torch.tensor(treg).float())
        return l

    @torch.no_grad()
    def predict(self, x, k=50):
        hm, wh, reg = self(x); p = hm.sigmoid(); keep = F.max_pool2d(p, 3, 1, 1).eq(p) & (p > 0.01); out = []
        for i in range(len(p)):
            idx = keep[i, 0].nonzero(); s = p[i, 0][keep[i, 0]]; o = s.argsort(descending=True)[:k]; idx = idx[o]
            off = reg[i][:, idx[:, 0], idx[:, 1]]                             # (2, m): x, y offsets
            cy = (idx[:, 0].float() + off[1]) * 4 - .5; cx = (idx[:, 1].float() + off[0]) * 4 - .5
            out.append(np.c_[cy.numpy(), cx.numpy(), s[o].numpy()])
        return out


DET = dict(yolo=YOLO, frcnn=FRCNN, centernet=CenterNet)


# ---------------------------------------------------------------- training / prediction
def pad32(x):
    H, W = x.shape[-2:]; return F.pad(x, (0, (-W) % 32, 0, (-H) % 32))


@torch.no_grad()
def predict_set(m, X, bs=10):
    m.eval(); P = []
    for i in range(0, len(X), bs):
        xb = [np.asarray(a, np.float32) for a in X[i:i + bs]]
        if len({a.shape for a in xb}) > 1:
            for a in xb: P += m.predict(pad32(torch.from_numpy(a)[None, None]))
        else:
            P += m.predict(pad32(torch.from_numpy(np.stack(xb))[:, None]))
    m.train()
    H = [np.asarray(a).shape for a in X]                                   # drop points that fall in the padding
    return [p[(p[:, 0] < h[0]) & (p[:, 1] < h[1])].astype(np.float64) for p, h in zip(P, H)]


def run(m, steps, get_batch, lr, tag, evalset):
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    t0 = time.time(); run_l = None; log = []; m.train()
    for step in range(1, steps + 1):
        x, b = get_batch(); loss = m.loss(torch.from_numpy(x), b)
        if not torch.isfinite(loss): print(tag, 'non-finite loss at step', step, flush=True); opt.zero_grad(); continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step(); sched.step()
        run_l = loss.item() if run_l is None else .98 * run_l + .02 * loss.item()
        if step % 100 == 0 or step == steps:
            r = dict(step=step, loss=round(run_l, 4), min=round((time.time() - t0) / 60, 1))
            if step == steps:                                              # test-set check only at the end (CPU budget)
                r.update(pr_metrics(*match(predict_set(m, evalset[0]), evalset[1])))
            log.append(r); print(tag, json.dumps(r), flush=True)
    return log


if __name__ == '__main__':
    det, mode = sys.argv[1], sys.argv[2]
    Xte, OBte = load_real('test')
    if mode == 'pre':
        steps, out, seed = int(sys.argv[3]), sys.argv[4], 0
        rng = np.random.default_rng(seed); torch.manual_seed(seed); m = DET[det]()
        log = run(m, steps, lambda: synth_batch(rng, BS), 2e-3, out, (Xte, OBte))
    else:
        n, init, steps, out = int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
        Xtr, OBtr = load_real('trainval')
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        sub = np.sort(rng.permutation(len(Xtr))[:n]); Xs, OBs = Xtr[sub], [OBtr[i] for i in sub]   # same subset as the U-Net
        m = DET[det]()
        if init != 'scratch': m.load_state_dict(torch.load(f'{R}runs/{init}.pt'))
        log = run(m, steps, lambda: real_batch(rng, Xs, OBs, BS), 1e-3 if init != 'scratch' else 2e-3, out, (Xte, OBte))
    torch.save(m.state_dict(), f'{R}runs/{out}.pt'); json.dump(log, open(f'{R}runs/{out}.json', 'w'))
    pd = np.load(ROOT + 'pcbdef/pcbdefect.npz', allow_pickle=True)
    for split, X in (('test', Xte), ('pd', list(pd['x']))):
        pickle.dump(predict_set(m, X), open(f'{R}preds/{out}_{split}.pkl', 'wb'))
    print(out, 'done', flush=True)
