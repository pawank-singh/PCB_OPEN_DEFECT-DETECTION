"""Train the heatmap detector.
  pretrain:  python train_hm.py pre <dr|plain> <steps> <out>
  finetune:  python train_hm.py ft <n_real_images> <init.pt|scratch> <steps> <out> [seed]
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import os, sys, time, json, numpy as np, torch
from common import HeatNet, gaussian_targets, focal_loss, decode, match, pr_metrics
import synth

torch.set_num_threads(2); SIG = 2.0; BS = 16; CROP = 160


def load_real(split):
    d = np.load(ROOT + f'real/deeppcb_{split}.npz', allow_pickle=True)
    return d['x'], list(d['opens']), list(d['others']), d['t']


def real_batch(rng, X, OB, n, size=CROP):
    xs, cs = [], []
    for _ in range(n):
        i = rng.integers(len(X)); x = X[i].astype(np.float32); b = OB[i].astype(np.float32)
        c = np.c_[(b[:, 0] + b[:, 1]) / 2, (b[:, 2] + b[:, 3]) / 2] if len(b) else np.zeros((0, 2), np.float32)
        H = x.shape[0]
        if rng.random() < .5: x = x[::-1]; c[:, 0] = H - 1 - c[:, 0]
        if rng.random() < .5: x = x[:, ::-1]; c[:, 1] = H - 1 - c[:, 1]
        if rng.random() < .5: x = x.T; c = c[:, ::-1]
        r0, c0 = rng.integers(0, H - size + 1, 2); c = c - [r0, c0]
        c = c[(c[:, 0] >= 0) & (c[:, 0] < size) & (c[:, 1] >= 0) & (c[:, 1] < size)]
        xs.append(np.ascontiguousarray(x[r0:r0 + size, c0:c0 + size])); cs.append(c)
    return np.stack(xs)[:, None], cs


@torch.no_grad()
def evaluate(m, X, OB, bs=20):
    m.eval(); preds = []
    for i in range(0, len(X), bs):
        preds += decode(m(torch.from_numpy(X[i:i + bs, None].astype(np.float32))))
    m.train(); S, T, ngt = match(preds, OB)
    return pr_metrics(S, T, ngt), preds


def synth_val(dr, n=96):
    rng = np.random.default_rng(123); X, C = synth.batch(rng, n, dr, CROP)
    B = [np.c_[c[:, 0] - 3, c[:, 0] + 3, c[:, 1] - 3, c[:, 1] + 3] if len(c) else np.zeros((0, 4)) for c in C]
    return X[:, 0], B


def run(model, steps, get_batch, lr, log_every, evalset=None, tag='', sval=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    t0 = time.time(); run_l = None; log = []
    for step in range(1, steps + 1):
        x, cs = get_batch(); tgt = gaussian_targets(x.shape[-2:], cs, SIG)
        loss = focal_loss(model(torch.from_numpy(x)), tgt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run_l = loss.item() if run_l is None else .98 * run_l + .02 * loss.item()
        if step % log_every == 0 or step == steps:
            r = dict(step=step, loss=round(run_l, 4), min=round((time.time() - t0) / 60, 1))
            if sval is not None and step % 300 == 0: r['synth_AP'] = round(evaluate(model, *sval)[0]['AP'], 4)
            if evalset is not None and (step % 500 == 0 or step == steps):
                r.update({('' if step == steps else 'real_') + k: v for k, v in evaluate(model, *evalset)[0].items()})
            log.append(r); print(tag, json.dumps(r), flush=True)
    return log


if __name__ == '__main__':
    mode = sys.argv[1]
    Xte, OBte, _, _ = load_real('test')
    if mode == 'pre':
        dr, steps, out = sys.argv[2] in ('dr', 'wide'), int(sys.argv[3]), sys.argv[4]; wide = sys.argv[2] == 'wide'
        rng = np.random.default_rng(0); torch.manual_seed(0); m = HeatNet()
        init = os.environ.get('INIT')                                # optional warm start (wide-conductor extension)
        if init: m.load_state_dict(torch.load(init))
        log = run(m, steps, lambda: synth.batch(rng, BS, dr, CROP, wide), 1e-3 if os.environ.get('INIT') else 3e-3, 100, (Xte, OBte), tag=out, sval=synth_val(dr))
    else:
        n, init, steps, out = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
        seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
        Xtr, OBtr, _, _ = load_real('trainval')
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        sub = np.sort(rng.permutation(len(Xtr))[:n]); Xs, OBs = Xtr[sub], [OBtr[i] for i in sub]
        m = HeatNet()
        if init != 'scratch': m.load_state_dict(torch.load(init))
        lr = 1e-3 if init != 'scratch' else 3e-3
        mix = float(os.environ.get('MIX', '0'))                      # fraction of each batch that is synthetic DR crops
        if mix > 0:
            ns = int(round(mix * BS))
            def get():
                xr, cr = real_batch(rng, Xs, OBs, BS - ns); xs_, cs_ = synth.batch(rng, ns, True, CROP)
                return np.concatenate([xr, xs_]), list(cr) + list(cs_)
        else:
            get = lambda: real_batch(rng, Xs, OBs, BS)
        log = run(m, steps, get, lr, 100, (Xte, OBte), tag=out)
    torch.save(m.state_dict(), ROOT + f'real/runs/{out}.pt')
    json.dump(log, open(ROOT + f'real/runs/{out}.json', 'w'))
