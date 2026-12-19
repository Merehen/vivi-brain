from __future__ import annotations
import numpy as np


def _comb2(x):
    return x * (x - 1) / 2.0


def ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    t = np.zeros((len(ua), len(ub)))
    np.add.at(t, (ia, ib), 1)
    sij = _comb2(t).sum(); sa = _comb2(t.sum(1)).sum(); sb = _comb2(t.sum(0)).sum()
    n = _comb2(len(a)); exp = sa * sb / n if n else 0
    mx = (sa + sb) / 2
    return 1.0 if mx == exp else float((sij - exp) / (mx - exp))


def purity(truth, pred):
    truth = np.asarray(truth); pred = np.asarray(pred); tot = 0
    for c in np.unique(pred):
        _, cnt = np.unique(truth[pred == c], return_counts=True)
        tot += cnt.max()
    return tot / len(truth)


def score(truth, pred):
    K = len(set(truth)); n = len(set(pred))
    r = n / K
    return {"ari": ari(truth, pred), "ratio": r, "purity": purity(truth, pred),
            "collapse": r < 0.5}
