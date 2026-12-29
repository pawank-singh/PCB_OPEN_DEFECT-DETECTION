"""Revision analyses (no training):
 (a) paired image-level bootstrap of the AP difference, pre-trained vs from scratch, for every paired run (DeepPCB test)
 (b) thresholds not tuned on the test data: zero-shot model's threshold chosen on DeepPCB trainval;
     PCB-Defect scored at each model's DeepPCB-test threshold (a different dataset)
Predictions are cached in $OPEN_DEFECT_ROOT/real/preds/."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import os, sys, json, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HeatNet, decode, match, pr_metrics
torch.set_num_threads(int(os.environ.get('THREADS', '1')))
R = ROOT + 'real/'; os.makedirs(R + 'preds', exist_ok=True)
te = np.load(R + 'deeppcb_test.npz', allow_pickle=True); Xte, OBte = te['x'], list(te['opens'])
tv = np.load(R + 'deeppcb_trainval.npz', allow_pickle=True); Xtv, OBtv = tv['x'], list(tv['opens'])
pd = np.load(ROOT + 'pcbdef/pcbdefect.npz', allow_pickle=True); Xpd, OBpd = list(pd['x']), list(pd['opens'])
PAIRS = [('ft_dr_10', 'scratch_10'), ('ft_dr_10_s1', 'scratch_10_s1'), ('ft_dr_10_s2', 'scratch_10_s2'),
         ('ft_dr_50', 'scratch_50'), ('ft_dr_50_s1', 'scratch_50_s1'), ('ft_dr_200', 'scratch_200'), ('ft_dr_1000', 'scratch_1000')]


@torch.no_grad()
def preds(name, split):
    f = f'{R}preds/{name}_{split}.pkl'
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    m = HeatNet(); m.load_state_dict(torch.load(f'{R}runs/{name}.pt')); m.eval(); P = []
    X = {'test': Xte, 'trainval': Xtv, 'pd': Xpd}[split]
    if split == 'pd':
        for x in X: P += decode(m(torch.from_numpy(x[None, None].astype(np.float32))))
    else:
        for i in range(0, len(X), 20): P += decode(m(torch.from_numpy(X[i:i + 20, None].astype(np.float32))))
    pickle.dump(P, open(f, 'wb')); print('predicted', name, split, flush=True); return P


def at_thr(P, OB, thr):
    S, T, g = match([p[p[:, 2] >= thr] for p in P], OB); tp = T.sum(); fp = (~T).sum()
    pr = tp / max(tp + fp, 1); rc = tp / g
    return dict(P=float(pr), R=float(rc), F1=float(2 * pr * rc / max(pr + rc, 1e-9)), FP=int(fp))


def paired_boot(Pa, Pb, OB, n=500, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        idx = rng.integers(0, len(OB), len(OB)); ob = [OB[i] for i in idx]
        a = pr_metrics(*match([Pa[i] for i in idx], ob))['AP']; b = pr_metrics(*match([Pb[i] for i in idx], ob))['AP']
        d.append(a - b)
    d = np.array(d); return dict(ci95=np.percentile(d, [2.5, 97.5]).tolist(), p_le0=float((d <= 0).mean()))


if __name__ == '__main__':
    out = {}
    # (a) paired statistics
    out['pairs'] = {}
    for a, b in PAIRS:
        Pa, Pb = preds(a, 'test'), preds(b, 'test')
        apa, apb = pr_metrics(*match(Pa, OBte))['AP'], pr_metrics(*match(Pb, OBte))['AP']
        out['pairs'][a] = dict(AP_pre=apa, AP_scratch=apb, diff=apa - apb, **paired_boot(Pa, Pb, OBte))
        print(a, json.dumps(out['pairs'][a]), flush=True)
        json.dump(out, open(R + 'runs/rev_analysis.json', 'w'), indent=1)
    # (b) thresholds chosen away from the test data
    Ptv = preds('pre_dr', 'trainval'); rtv = pr_metrics(*match(Ptv, OBtv))
    Pte = preds('pre_dr', 'test'); rte = pr_metrics(*match(Pte, OBte))
    out['pre_dr_deeppcb'] = dict(thr_trainval=rtv['thr'], at_trainval_thr=at_thr(Pte, OBte, rtv['thr']),
                                 thr_test=rte['thr'], at_test_thr=dict(P=rte['P'], R=rte['R'], F1=rte['F1']))
    print('pre_dr deeppcb', json.dumps(out['pre_dr_deeppcb']), flush=True)
    out['pd_at_deeppcb_thr'] = {}
    for name in ['pre_dr', 'pre_plain', 'ft_dr_1000', 'scratch_1000', 'ft_dr_200', 'scratch_200', 'ft_dr_50', 'scratch_50', 'ft_dr_10', 'scratch_10']:
        thr = pr_metrics(*match(preds(name, 'test'), OBte))['thr']; P = preds(name, 'pd'); r = pr_metrics(*match(P, OBpd))
        out['pd_at_deeppcb_thr'][name] = dict(thr_deeppcb=thr, transferred=at_thr(P, OBpd, thr),
                                              oracle=dict(thr=r['thr'], P=r['P'], R=r['R'], F1=r['F1']), AP=r['AP'])
        print('pd', name, json.dumps(out['pd_at_deeppcb_thr'][name]), flush=True)
        json.dump(out, open(R + 'runs/rev_analysis.json', 'w'), indent=1)
