import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Genie upper bound for CSS codes: revealing the X-part of the error can only increase G_sigma:
   G_sigma <= E_x G_sigma(x),  G_sigma(x) = factor of the same code under the per-qubit Z-flip channel
   lam_i = (l_i, l_i, 1),  l_i = 1 - 2 P(z_i = 1 | x_i):  x_i = 0 -> l0 = (pI - pZ)/(pI + pZ),  x_i = 1 -> l1 = (pX - pY)/(pX + pY).
Exact evaluation for r <= ~22 via the stabilizer-group WHT (smallr), with x sampled from its prior."""
import sys; sys.path.insert(0, f'{REPO}/theory')
import numpy as np
from smallr import wht, pack
def probs(lam):
    lx, ly, lz = lam
    return (1 + lx + ly + lz) / 4, (1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4   # pI pX pY pZ
def genie_params(lam):
    pI, pX, pY, pZ = probs(lam)
    return pX + pY, (pI - pZ) / (pI + pZ), ((pX - pY) / (pX + pY) if pX + pY > 0 else 0.0)
def logG_x(c, sigs, l0, l1, Emask):
    """exact ln G_sigma under per-qubit (l_i, l_i, 1) channels; Emask = packed mask of qubits with x_i = 1"""
    def f(xb):
        a = np.bitwise_count(xb & ~Emask).sum(1); b = np.bitwise_count(xb & Emask).sum(1)
        out = l0 ** a.astype(float)
        return out * (l1 ** b.astype(float)) if l1 != 0 else out * (b == 0)
    q = wht(f(c.Gx)) / 2 ** c.r; ok = q > 1e-300; q = q[ok]
    return np.array([np.sum((wht(f(c.Gx ^ sx)) / 2 ** c.r)[ok] ** 2 / q) for sx, sz in sigs])
def mu_genie_exact(c, sigs, lam, nx=200, seed=0):
    pxy, l0, l1 = genie_params(lam); rng = np.random.default_rng(seed); Gs = []
    for _ in range(nx):
        E = pack((rng.random(c.m) < pxy).astype(np.uint8))[0]
        Gs.append(logG_x(c, sigs, l0, l1, E))
    Gs = np.array(Gs)                       # nx x nsig
    Gmean = Gs.mean(0); Gerr = Gs.std(0) / np.sqrt(nx)
    lg = np.log(Gmean); k = c.k
    return float(np.exp(lg.mean() / k)), float(np.exp(np.log(Gmean + 2 * Gerr).mean() / k))
