"""Rigorous bounds on the letter factor G_sigma, evaluated exactly for codes with r <= ~22 (stabilizer-group WHT).
  lower: variational Cauchy-Schwarz  G >= N^2 / D,  N = sum_x lam(x)^{1+b},  D = sum_{x,y} lam(x)^b lam(y)^b lam(xy)  (x, y in sigma.S)
  upper: genie (reveal the X-part of the error): G <= E_x G(x), G(x) = factor under the per-qubit channel (l_i, l_i, 1).
For large codes the same N and D are estimated by Monte Carlo (learnmem.mc)."""
import numpy as np
from .smallr import wht, pack

def cs_bound(c, sig, lam, beta=1.0):
    """exact ln of the variational bound for one letter sig = (packed x, packed z) on a smallr.Code c"""
    lam = np.asarray(lam, float); c0 = np.stack(c.counts()); cs = np.stack(c.counts(*sig))
    P = lambda cnt, e: np.prod([lam[a] ** (e[a] * cnt[a]) for a in range(3)], 0)
    b = (beta,) * 3 if np.isscalar(beta) else beta
    phi = P(cs, b); N = np.sum(P(cs, (1, 1, 1)) * phi)
    C = wht(wht(phi) ** 2) / 2 ** c.r; D = np.sum(P(c0, (1, 1, 1)) * C)
    return 2 * np.log(N) - np.log(D)

def mu_lower_exact(c, letters, lam, beta=1.5):
    lg = np.array([cs_bound(c, s, lam, beta) for s in letters]); return float(np.exp(lg.mean() / c.k))

def probs(lam):
    lx, ly, lz = lam
    return (1 + lx + ly + lz) / 4, (1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4

def genie_params(lam):
    pI, pX, pY, pZ = probs(lam)
    return pX + pY, (pI - pZ) / (pI + pZ), ((pX - pY) / (pX + pY) if pX + pY > 0 else 0.0)

def _logG_x(c, letters, l0, l1, E):
    def f(xb):
        a = np.bitwise_count(xb & ~E).sum(1); b = np.bitwise_count(xb & E).sum(1)
        out = l0 ** a.astype(float)
        return out * (l1 ** b.astype(float)) if l1 != 0 else out * (b == 0)
    q = wht(f(c.Gx)) / 2 ** c.r; ok = q > 1e-300; q = q[ok]
    return np.array([np.sum((wht(f(c.Gx ^ sx)) / 2 ** c.r)[ok] ** 2 / q) for sx, sz in letters])

def mu_upper_genie(c, letters, lam, nx=200, seed=0):
    """genie upper bound on mu (x sampled from its prior; returns estimate and estimate + 2 s.e.)"""
    pxy, l0, l1 = genie_params(lam); rng = np.random.default_rng(seed)
    G = np.array([_logG_x(c, letters, l0, l1, pack((rng.random(c.m) < pxy).astype(np.uint8))[0]) for _ in range(nx)])
    Gm, Ge = G.mean(0), G.std(0) / np.sqrt(nx)
    return float(np.exp(np.log(Gm).mean() / c.k)), float(np.exp(np.log(Gm + 2 * Ge).mean() / c.k))
