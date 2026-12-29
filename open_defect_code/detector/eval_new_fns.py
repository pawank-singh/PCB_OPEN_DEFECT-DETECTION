"""The two metric helpers of eval_new.py, importable without running its evaluation loop."""
import numpy as np
from common import match, pr_metrics


def r1fpi(S, Tt, g, nimg):
    """Recall at an average of one false positive per image."""
    o = np.argsort(-S); fp = np.cumsum(~Tt[o]); tp = np.cumsum(Tt[o]); k = np.searchsorted(fp, nimg, 'right') - 1
    return float(tp[k] / g) if k >= 0 else 0.


def boot(P, OB, n=1000, seed=0):
    """Image-level bootstrap 95% interval of AP."""
    rng = np.random.default_rng(seed); a = []
    for _ in range(n):
        idx = rng.integers(0, len(OB), len(OB)); a.append(pr_metrics(*match([P[i] for i in idx], [OB[i] for i in idx]))['AP'])
    return np.percentile(a, [2.5, 97.5]).tolist()
