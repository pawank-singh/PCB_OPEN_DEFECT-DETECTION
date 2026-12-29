import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import time, json, numpy as np, torch, torch.nn.functional as F
from model import OpenNet

torch.set_num_threads(2); torch.manual_seed(0)
STEPS, BS, LR = 1000, 128, 3e-3


def load(name):
    d = np.load(ROOT + f'npz/{name}.npz')
    x = 1 - torch.from_numpy(d['imgs']).float().unsqueeze(1)      # wire = 1, background = 0
    return x, torch.from_numpy(d['boxes']).long(), torch.from_numpy(d['centers']).long()


def augment(x, b):
    """Random flip/transpose of the whole batch. The box is transformed too, and we track which
    axes were reversed. The dataset labels an open at (box top + 1, box left + 1): the box starts at
    the gap's top-left corner and sticks out one pixel bottom/right. After a flip, the box sticks out
    on the other side, so the same visual rule becomes r0 + 2 on a reversed axis."""
    b = b.clone(); rev = torch.zeros(2, dtype=torch.long)
    if torch.rand(1) < .5: x = x.flip(2); b[:, [0, 1]] = 47 - b[:, [1, 0]]; rev[0] ^= 1
    if torch.rand(1) < .5: x = x.flip(3); b[:, [2, 3]] = 47 - b[:, [3, 2]]; rev[1] ^= 1
    if torch.rand(1) < .5: x = x.transpose(2, 3); b = b[:, [2, 3, 0, 1]]; rev = rev.flip(0)
    return x, b, rev


def target(b, rev=torch.zeros(2, dtype=torch.long)):
    return (b[:, 0] + 1 + rev[0]) * 48 + (b[:, 2] + 1 + rev[1])


@torch.no_grad()
def evaluate(m, x, b, c, bs=512):
    m.eval(); P = []
    for i in range(0, len(x), bs): P.append(m(x[i:i + bs]).argmax(1))
    m.train(); p = torch.cat(P); pr, pc = p // 48, p % 48
    return dict(exact=(pr.eq(c[:, 0]) & pc.eq(c[:, 1])).float().mean().item(),
                in_box=((pr >= b[:, 0]) & (pr <= b[:, 1]) & (pc >= b[:, 2]) & (pc <= b[:, 3])).float().mean().item(),
                region=((pr // 6) * 8 + pc // 6).eq((c[:, 0] // 6) * 8 + c[:, 1] // 6).float().mean().item(),
                within1=(torch.maximum((pr - c[:, 0]).abs(), (pc - c[:, 1]).abs()) <= 1).float().mean().item())


if __name__ == '__main__':
    xtr, btr, _ = load('train'); xva, bva, cva = load('val')
    m = OpenNet(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
    log = []; t0 = time.time(); run = 0
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(xtr), (BS,))
        x, b, rev = augment(xtr[idx], btr[idx])
        loss = F.cross_entropy(m(x), target(b, rev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run = .98 * run + .02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0 or step == STEPS:
            full = step == STEPS
            r = evaluate(m, xva if full else xva[:4000], bva if full else bva[:4000], cva if full else cva[:4000])
            r.update(step=step, loss=round(run, 4), minutes=round((time.time() - t0) / 60, 1)); log.append(r)
            print(json.dumps(r), flush=True)
            torch.save(m.state_dict(), ROOT + 'out/opennet.pt'); json.dump(log, open(ROOT + 'out/train_log.json', 'w'))
