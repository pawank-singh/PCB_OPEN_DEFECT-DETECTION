"""Table 6, naive row under the same protocol as the label-consistent row: same 1,000-step schedule,
flip augmentation with the naive label (box corner + 1 after the flip), evaluated on the 24,215-image test split."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import json, time, torch, torch.nn.functional as F
import train
from train import load, augment, evaluate, OpenNet, STEPS, BS, LR
torch.set_num_threads(2); torch.manual_seed(0)
xtr, btr, _ = load('train'); xte, bte, cte = load('test')
m = OpenNet(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15); t0 = time.time()
for step in range(1, STEPS + 1):
    idx = torch.randint(0, len(xtr), (BS,)); x, b, rev = augment(xtr[idx], btr[idx])
    loss = F.cross_entropy(m(x), train.target(b))                 # naive: ignores which axes were reversed
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 250 == 0: print(step, round(loss.item(), 4), round((time.time() - t0) / 60, 1), flush=True)
r = evaluate(m, xte, bte, cte); r['steps'] = STEPS; print(json.dumps(r))
json.dump(r, open(ROOT + 'out/naive_test.json', 'w'), indent=1)
