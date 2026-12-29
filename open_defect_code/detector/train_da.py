"""Design-aware heatmap detector: the same U-Net with two input channels (test image, defect-free template).
Same steps, crops, batch, schedule, seeds and DeepPCB subsets as train_hm.py.
  pretrain:  python train_da.py pre <steps> <out>                   (synth_pair, DR)
  finetune:  python train_da.py ft <n_real> <init|scratch> <steps> <out> [seed]
Writes runs/<out>.pt, runs/<out>.json and preds/<out>_test.pkl (points with scores, same format as the other models)."""
import os, sys, json, pickle, numpy as np, torch, torch.nn as nn
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from paths import ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HeatNet, block, decode, match, pr_metrics
import synth_pair
from train_hm import run as _run_unused, BS, CROP  # noqa: F401  (constants shared with the single-input U-Net)
import train_hm

torch.set_num_threads(2); torch.set_flush_denormal(True)
R = ROOT + 'real/'


class HeatNet2(HeatNet):
    def __init__(self):
        super().__init__(); a = 32; self.e1 = nn.Sequential(block(2, a), block(a, a))


def load(split):
    d = np.load(f'{R}deeppcb_{split}.npz', allow_pickle=True)
    return np.stack([d['x'], d['t']], 1), list(d['opens'])            # (N, 2, 320, 320)


def real_batch(rng, X, OB, n, size=CROP):
    """train_hm.real_batch with the template carried through the same flips, transpose and crop."""
    xs, cs = [], []
    for _ in range(n):
        i = rng.integers(len(X)); x = X[i].astype(np.float32); b = OB[i].astype(np.float32)
        c = np.c_[(b[:, 0] + b[:, 1]) / 2, (b[:, 2] + b[:, 3]) / 2] if len(b) else np.zeros((0, 2), np.float32)
        H = x.shape[1]
        if rng.random() < .5: x = x[:, ::-1]; c[:, 0] = H - 1 - c[:, 0]
        if rng.random() < .5: x = x[:, :, ::-1]; c[:, 1] = H - 1 - c[:, 1]
        if rng.random() < .5: x = x.transpose(0, 2, 1); c = c[:, ::-1]
        r0, c0 = rng.integers(0, H - size + 1, 2); c = c - [r0, c0]
        c = c[(c[:, 0] >= 0) & (c[:, 0] < size) & (c[:, 1] >= 0) & (c[:, 1] < size)]
        xs.append(np.ascontiguousarray(x[:, r0:r0 + size, c0:c0 + size])); cs.append(c)
    return np.stack(xs), cs


@torch.no_grad()
def predict(m, X, bs=20):
    m.eval(); P = []
    for i in range(0, len(X), bs): P += decode(m(torch.from_numpy(X[i:i + bs].astype(np.float32))))
    m.train(); return P


def train(m, steps, get, lr, tag, Xte, OBte):
    log = train_hm.run(m, steps, get, lr, 100, None, tag=tag)
    r = pr_metrics(*match(predict(m, Xte), OBte)); log[-1].update(r); print(tag, json.dumps(log[-1]), flush=True)
    return log


if __name__ == '__main__':
    mode = sys.argv[1]; Xte, OBte = load('test')
    if mode == 'pre':
        steps, out = int(sys.argv[2]), sys.argv[3]
        rng = np.random.default_rng(0); torch.manual_seed(0); m = HeatNet2()
        log = train(m, steps, lambda: synth_pair.batch(rng, BS, CROP), 3e-3, out, Xte, OBte)
    else:
        n, init, steps, out = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
        seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
        Xtr, OBtr = load('trainval')
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        sub = np.sort(rng.permutation(len(Xtr))[:n]); Xs, OBs = Xtr[sub], [OBtr[i] for i in sub]   # same subset as train_hm
        m = HeatNet2()
        if init != 'scratch': m.load_state_dict(torch.load(f'{R}runs/{init}.pt'))
        log = train(m, steps, lambda: real_batch(rng, Xs, OBs, BS), 1e-3 if init != 'scratch' else 3e-3, out, Xte, OBte)
    torch.save(m.state_dict(), f'{R}runs/{out}.pt'); json.dump(log, open(f'{R}runs/{out}.json', 'w'))
    pickle.dump([p.astype(np.float64) for p in predict(m, Xte)], open(f'{R}preds/{out}_test.pkl', 'wb'))
    print(out, 'done', flush=True)
