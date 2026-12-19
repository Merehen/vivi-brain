"""Движок понятий (этап 1).

Идея: сырые наблюдения хранятся как эпизодическая память. Понятия — это
вывод из эпизодов, а не отдельное хранилище, поэтому любое слияние и
расщепление обратимо: переразбиение всегда считается заново по эпизодам.

Модель: смесь гауссиан с общей диагональной дисперсией (tied-diag).
Цена понятия — только d средних, поэтому малые виды (5 точек) не штрафуются
сильнее, чем крупные. Число понятий выбирается по BIC. Констант, подобранных
под мир, нет:
  - порог «новое» = квантиль хи-квадрат уровня 1 - 1/n (ложных «новых» за поток
    в среднем меньше одного — выводится из длины потока);
  - переразбиение при удвоении числа эпизодов (расписание без параметров);
  - kmax = n // (d + 1): понятие не оценивается по меньшему числу точек, чем d + 1;
  - перебор k прекращается, когда k вдвое превысил лучший по BIC (структурное правило);
  - числовые допуски EM (tol, iters, floor) — вычислительные, на результат не влияют.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

_TOL = 1e-7
_ITERS = 200
_FLOOR = 1e-9
_RESTARTS = 3


def _kpp(X, k, rng):
    n = len(X)
    c = [X[rng.integers(n)]]
    d2 = ((X - c[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        c.append(X[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
    return np.array(c)


def _loglik_matrix(X, mu, var, logpi):
    # (n,k): log pi_k + log N(x | mu_k, diag var)
    d = X.shape[1]
    z = ((X[:, None, :] - mu[None]) ** 2 / var).sum(2)
    return logpi[None] - 0.5 * (z + np.log(var).sum() + d * np.log(2 * np.pi))


def _em(X, k, rng):
    n, d = X.shape
    mu = _kpp(X, k, rng)
    var = np.maximum(X.var(0), _FLOOR)
    pi = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(_ITERS):
        L = _loglik_matrix(X, mu, var, np.log(pi))
        mx = L.max(1, keepdims=True)
        ll = float((mx[:, 0] + np.log(np.exp(L - mx).sum(1))).sum())
        R = np.exp(L - mx); R /= R.sum(1, keepdims=True)
        nk = R.sum(0) + 1e-12
        mu = (R.T @ X) / nk[:, None]
        res = ((X[:, None, :] - mu[None]) ** 2 * R[:, :, None]).sum((0, 1)) / n
        var = np.maximum(res, _FLOOR * max(X.var(0).max(), _FLOOR))
        pi = nk / n
        if abs(ll - prev) <= _TOL * abs(ll):
            break
        prev = ll
    L = _loglik_matrix(X, mu, var, np.log(pi))
    mx = L.max(1, keepdims=True)
    ll = float((mx[:, 0] + np.log(np.exp(L - mx).sum(1))).sum())
    return ll, mu, var, pi


def fit(X, rng=None):
    """Выбор числа понятий по BIC. Возвращает (labels, mu, var, pi)."""
    rng = rng or np.random.default_rng(0)
    n, d = X.shape
    kmax = max(1, n // (d + 1))
    best = None
    for k in range(1, kmax + 1):
        cand = None
        for _ in range(_RESTARTS):
            r = _em(X, k, rng)
            if cand is None or r[0] > cand[0]:
                cand = r
        ll, mu, var, pi = cand
        p = k * d + (k - 1) + d
        bic = -2 * ll + p * np.log(n)
        if best is None or bic < best[0]:
            best = (bic, mu, var, pi, k)
        elif k > 2 * best[4]:        # BIC унимодален по k: после удвоения лучшего k дальше не ищем
            break
    _, mu, var, pi, _k = best
    lab = _loglik_matrix(X, mu, var, np.log(pi)).argmax(1)
    return lab, mu, var, pi


class ConceptEngine:
    """Поток наблюдений -> устойчивые идентификаторы понятий."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.X = []
        self.ids = []              # идентификатор понятия каждого эпизода (актуальный)
        self.arrival = []          # идентификатор, выданный при поступлении
        self.mu = self.var = self.cid = None
        self.next_id = 0
        self._next_refit = 2
        self.n_refits = 0

    # --- поступление ----------------------------------------------------
    def observe(self, x):
        x = np.asarray(x, float)
        n = len(self.X) + 1
        cid = None
        if self.mu is not None:
            d = len(x)
            z = ((x - self.mu) ** 2 / self.var).sum(1)
            j = int(z.argmin())
            if z[j] <= chi2.ppf(1 - 1.0 / (n + 1), d):
                cid = int(self.cid[j])
        if cid is None:                      # новое: временное понятие до переразбиения
            cid = self.next_id; self.next_id += 1
        self.X.append(x); self.ids.append(cid); self.arrival.append(cid)
        if n >= self._next_refit:
            self.consolidate()
            self._next_refit = 2 * n
        return cid

    # --- консолидация ---------------------------------------------------
    def consolidate(self):
        X = np.array(self.X)
        if len(X) < X.shape[1] + 1:
            return
        lab, mu, var, pi = fit(X, self.rng)
        old = np.array(self.ids)
        old_u = np.unique(old); new_u = np.unique(lab)
        M = np.zeros((len(new_u), len(old_u)))
        for a, nu in enumerate(new_u):
            for b, ou in enumerate(old_u):
                M[a, b] = ((lab == nu) & (old == ou)).sum()
        rows, cols = linear_sum_assignment(-M)
        mapping = {}
        for r, c in zip(rows, cols):
            if M[r, c] > 0:
                mapping[new_u[r]] = old_u[c]
        for nu in new_u:
            if nu not in mapping:
                mapping[nu] = self.next_id; self.next_id += 1
        self.ids = [mapping[l] for l in lab]
        keep = np.unique(lab)
        self.mu = mu[keep]; self.var = var
        self.cid = np.array([mapping[k] for k in keep])
        self.n_refits += 1


def run_stream(X):
    """Итоговые метки после последней консолидации."""
    e = ConceptEngine()
    for x in X:
        e.observe(x)
    e.consolidate()
    return np.array(e.ids)


def run_stream_online(X):
    """Метки, выданные в момент поступления (без последующей правки): честная онлайн-метрика."""
    e = ConceptEngine()
    for x in X:
        e.observe(x)
    return np.array(e.arrival)
