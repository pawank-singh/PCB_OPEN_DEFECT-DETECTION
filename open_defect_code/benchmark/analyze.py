"""Test-set evaluation and error analysis (task 4)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from model import OpenNet
from train import load

torch.set_num_threads(2); torch.manual_seed(0)
m = OpenNet(); m.load_state_dict(torch.load(ROOT + 'out/opennet.pt')); m.eval()


@torch.no_grad()
def logits(x, bs=1024):
    return torch.cat([m(x[i:i + bs]) for i in range(0, len(x), bs)])


def score(L, b, c):
    p = L.argmax(1); pr, pc = p // 48, p % 48
    exact = pr.eq(c[:, 0]) & pc.eq(c[:, 1])
    inbox = (pr >= b[:, 0]) & (pr <= b[:, 1]) & (pc >= b[:, 2]) & (pc <= b[:, 3])
    return exact, inbox, pr, pc


out = {}
# 1) held-out test set + validation + (for completeness) training set: every unique image
@torch.no_grad()
def argmax_only(x, bs=1024):
    return torch.cat([m(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


for name in ['test', 'val', 'train']:
    x, b, c = load(name)
    p = argmax_only(x); pr, pc = p // 48, p % 48
    exact = pr.eq(c[:, 0]) & pc.eq(c[:, 1])
    inbox = (pr >= b[:, 0]) & (pr <= b[:, 1]) & (pc >= b[:, 2]) & (pc <= b[:, 3])
    region = ((pr // 6) * 8 + pc // 6).eq((c[:, 0] // 6) * 8 + c[:, 1] // 6)
    out[name] = dict(n=len(x), exact_errors=int((~exact).sum()), box_errors=int((~inbox).sum()),
                     region_errors=int((~region).sum()))
    print(name, out[name], flush=True)
    if name == 'test': xt, bt, ct = x, b, c
    del x, b, c
Lt = logits(xt)

# 2) confidence and margin on the test set
P = Lt.softmax(1); top2 = P.topk(2, 1)
conf, second = top2.values[:, 0], top2.values[:, 1]
out['test_conf'] = dict(min=conf.min().item(), p01=conf.quantile(.001).item(), median=conf.median().item())
out['test_runner_up_prob'] = dict(max=second.max().item(), median=second.median().item())
# where is the runner-up? distance from the true open, and is it a dead-end of a wire?
r2 = top2.indices[:, 1]; rr, rc = r2 // 48, r2 % 48
d2 = torch.maximum((rr - ct[:, 0]).abs(), (rc - ct[:, 1]).abs())
out['runner_up_adjacent_to_true(<=1px)_frac'] = (d2 <= 1).float().mean().item()

# 3) stress test: flip a growing number of random pixels and see where accuracy breaks
x0, b0, c0 = xt[:4000], bt[:4000], ct[:4000]
noise = {}
for k in [0, 5, 10, 20, 40, 80]:
    xn = x0.clone()
    if k:
        idx = torch.randint(0, 2304, (len(xn), k))
        flat = xn.view(len(xn), -1); flat.scatter_(1, idx, 1 - flat.gather(1, idx))
    ex, ib, *_ = score(logits(xn), b0, c0)
    noise[k] = dict(exact=ex.float().mean().item(), in_box=ib.float().mean().item())
    print('noise', k, noise[k], flush=True)
out['noise_flipped_pixels'] = noise
# second stress test: erase (whiten) a random 6x6 patch that does NOT contain the open
xn = x0.clone(); g = torch.Generator().manual_seed(0); made = 0
for i in range(len(xn)):
    while True:
        r, cc = torch.randint(0, 43, (2,), generator=g).tolist()
        if not (r - 2 <= c0[i, 0] <= r + 7 and cc - 2 <= c0[i, 1] <= cc + 7): break
    xn[i, 0, r:r + 6, cc:cc + 6] = 0
ex, ib, pr_e, pc_e = score(logits(xn), b0, c0)
out['erase_6x6_patch_elsewhere'] = dict(exact=ex.float().mean().item(), in_box=ib.float().mean().item())
print('erase', out['erase_6x6_patch_elsewhere'])
json.dump(out, open(ROOT + 'out/analysis.json', 'w'), indent=1)

# Figures ---------------------------------------------------------------
def panel(a, img, heat, c, pr, pc, title):
    a.imshow(1 - img, cmap='gray', interpolation='none', vmin=0, vmax=1)
    a.imshow(heat, cmap='magma', alpha=.35)
    a.plot(c[1], c[0], 'o', mfc='none', mec='lime', ms=10, mew=2); a.plot(pc, pr, 'x', c='red', ms=9, mew=2)
    a.set_title(title, fontsize=8); a.axis('off')

# lowest-confidence test circuits, with the runner-up marked
order = conf.argsort()[:8]
fig, ax = plt.subplots(2, 4, figsize=(13, 7))
for a, i in zip(ax.ravel(), order.tolist()):
    p = P[i].argmax().item()
    panel(a, xt[i, 0], P[i].view(48, 48).log10().clamp(-4), ct[i], p // 48, p % 48,
          f'test #{i}: p={conf[i]:.3f}, runner-up {second[i]:.3f}')
    a.plot(rc[i], rr[i], '+', c='cyan', ms=10, mew=2)
plt.suptitle('Least confident test predictions (all correct). ○ true open, × prediction, + runner-up; heatmap on log scale')
plt.tight_layout(); plt.savefig(ROOT + 'out/least_confident.png', dpi=85)

# failures under 40 flipped pixels
xn = x0.clone(); g = torch.Generator().manual_seed(3)
idx = torch.randint(0, 2304, (len(xn), 40), generator=g); flat = xn.view(len(xn), -1)
flat.scatter_(1, idx, 1 - flat.gather(1, idx))
Ln = logits(xn); ex, ib, prn, pcn = score(Ln, b0, c0); Pn = Ln.softmax(1)
bad = torch.where(~ib)[0][:8]
fig, ax = plt.subplots(2, 4, figsize=(13, 7))
for a, i in zip(ax.ravel(), bad.tolist()):
    panel(a, xn[i, 0], Pn[i].view(48, 48), c0[i], prn[i], pcn[i], f'#{i}: pred ({prn[i]},{pcn[i]}) true {tuple(c0[i].tolist())}')
for a in ax.ravel()[len(bad):]: a.axis('off')
plt.suptitle('Failures with 40 random pixels flipped. ○ true open, × prediction')
plt.tight_layout(); plt.savefig(ROOT + 'out/noise_failures.png', dpi=85)
