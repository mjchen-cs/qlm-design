import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Finite-size model for random stabilizer codes, noise lam = (t, t, lZ) (depolarizing: t = lZ = eta).
Types of a Pauli string: (n_I, n_XY, n_Z); count = m!/(n_I! n_XY! n_Z!) 2^{n_XY}; weight lam^2 = t^{2 n_XY} lZ^{2 n_Z}.
Expected number in a coset: nu = count * 2^r/(4^m - 1).
  annealed:  log2 T_a = log2 sum_types nu*w                      (m -> infinity limit kappa^{1/R}/2 inside the window)
  quenched (finite-m REM): log2 T_q = log2 sum_{types: nu >= 1} nu*w   (types expected to be absent are dropped)
mu_model = 2^{(1 - 4^-k) log2 T / k}."""
import numpy as np
from math import lgamma, log
LN2 = log(2)
def _grid(m):
    nI, nXY = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij"); nZ = m - nI - nXY; ok = nZ >= 0
    return nI[ok], nXY[ok], nZ[ok]
_lg = np.vectorize(lgamma)
_cache = {}
def logcount(m):
    if m not in _cache:
        nI, nXY, nZ = _grid(m)
        lc = (lgamma(m + 1) - _lg(nI + 1) - _lg(nXY + 1) - _lg(nZ + 1)) / LN2 + nXY
        _cache[m] = (nXY, nZ, lc)
    return _cache[m]
def log2T(m, k, t, lZ, mode):
    nXY, nZ, lc = logcount(m); r = m - k
    lnu = lc + r - np.log2(4.0 ** m - 1) if m < 500 else lc + r - 2 * m
    lw = 2 * nXY * np.log2(t) + 2 * nZ * np.log2(lZ)
    mask = np.ones_like(lnu, bool) if mode == "annealed" else (lnu >= 0)
    # exclude the identity type (n_XY = n_Z = 0) for sigma != I
    mask &= ~((nXY == 0) & (nZ == 0))
    v = lnu[mask] + lw[mask]
    if v.size == 0: return -np.inf
    mx = v.max(); return mx + np.log2(np.sum(2.0 ** (v - mx)))
def mu_model(m, k, t, lZ, mode="quenched"):
    return 2 ** ((1 - 4.0 ** -k) * log2T(m, k, t, lZ, mode) / k)
def thr_model(m, k, lZ, mode="quenched", depol=False, lo=0.0, hi=0.95, it=30):
    f = lambda t: mu_model(m, k, t, t if depol else lZ, mode)
    if f(hi) < .5: return np.nan
    for _ in range(it):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < .5 else (lo, mid)
    return (lo + hi) / 2
