import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Monte Carlo free-energy estimator for the Cauchy-Schwarz bound  G_sigma >= T_sigma^2 / U_sigma  at any block length.

  T_sigma = sum_{x in sigma S} lam(x)^2                      (one replica on the coset sigma.S)
  U_sigma = sum_{x,y in sigma S} lam(x) lam(y) lam(x y)       (two coupled replicas)

Both are positive partition functions (lam > 0) of spin systems whose spins are the stabilizer-generator
coefficients; the Boltzmann weight is a product of per-qubit factors.  ln Z is estimated by annealed importance
sampling (AIS) from beta = 0 (uniform over the coset, Z_0 = 2^{R r}) to beta = 1, with heat-bath sweeps; a
thermodynamic-integration (TI) estimate is returned as a cross-check.  The 2^{r} prefactors cancel in
ln G_bound = 2 ln T - ln U.
Pauli encoding per qubit: bits (x | z<<1): 0=I, 1=X, 2=Z, 3=Y.
"""
import numpy as np
from numba import njit, prange

def code_arrays(sx, sz):
    """stabilizer generators (r x m binary) -> padded support lists"""
    r, m = sx.shape
    P = (sx.astype(np.uint8) | (sz.astype(np.uint8) << 1))
    lens = (P != 0).sum(1); L = int(lens.max())
    gidx = np.zeros((r, L), np.int32); gpau = np.zeros((r, L), np.uint8)
    for j in range(r):
        s = np.nonzero(P[j])[0]; gidx[j, :len(s)] = s; gpau[j, :len(s)] = P[j, s]
    return gidx, gpau, lens.astype(np.int32)

def letter_paulis(sigx, sigz):
    return (np.asarray(sigx, np.uint8) | (np.asarray(sigz, np.uint8) << 1))

def tables(lam, beta=1.0):
    """variational Cauchy-Schwarz bound with phi(x) = lam(x)^beta (beta = 1: T^2/U):
    N = sum_x lam(x)^{1+beta}:            L1[p] = (1+beta) ln lam_p
    D = sum_{x,y} lam(x)^b lam(y)^b lam(xy): L2[p + 4 q] = beta (ln lam_p + ln lam_q) + ln lam_{p^q}"""
    lx, ly, lz = lam; ll = np.log(np.array([1.0, lx, lz, ly]))       # index by encoding I,X,Z,Y
    L1 = (1 + beta) * ll
    L2 = np.array([beta * (ll[p] + ll[q]) + ll[p ^ q] for q in range(4) for p in range(4)])
    return L1, L2

@njit(cache=True)
def _energy(p, R, L, m):
    e = 0.0
    if R == 1:
        for i in range(m): e += L[p[0, i]]
    else:
        for i in range(m): e += L[p[0, i] + 4 * p[1, i]]
    return e

@njit(parallel=True, cache=True)
def _ais(sig, gidx, gpau, glen, L, R, betas, nchains, seed):
    m = sig.shape[0]; r = gidx.shape[0]; N = betas.shape[0]
    logw = np.zeros(nchains); Emean = np.zeros((nchains, N))
    for c in prange(nchains):
        np.random.seed(seed + 7919 * c)
        p = np.zeros((R, m), np.uint8)
        for a in range(R):
            for i in range(m): p[a, i] = sig[i]
            for j in range(r):                        # uniform random coset element
                if np.random.random() < 0.5:
                    for t in range(glen[j]): p[a, gidx[j, t]] ^= gpau[j, t]
        E = _energy(p, R, L, m)
        Emean[c, 0] = E
        for s in range(1, N):
            b = betas[s]
            logw[c] += (b - betas[s - 1]) * E
            for a in range(R):                        # one heat-bath sweep per replica
                for j0 in range(r):
                    j = np.random.randint(r)
                    d = 0.0
                    for t in range(glen[j]):
                        i = gidx[j, t]; g = gpau[j, t]
                        if R == 1:
                            d += L[p[0, i] ^ g] - L[p[0, i]]
                        else:
                            if a == 0: d += L[(p[0, i] ^ g) + 4 * p[1, i]] - L[p[0, i] + 4 * p[1, i]]
                            else:      d += L[p[0, i] + 4 * (p[1, i] ^ g)] - L[p[0, i] + 4 * p[1, i]]
                    x = b * d
                    acc = 1.0 / (1.0 + np.exp(-x)) if x > -50 else 0.0
                    if np.random.random() < acc:
                        for t in range(glen[j]): p[a, gidx[j, t]] ^= gpau[j, t]
                        E += d
            Emean[c, s] = E
    return logw, Emean

def logZ(sig, garr, L, R, nsteps=400, nchains=64, seed=0, power=1.0):
    """returns (lnZ_AIS - R r ln2, its bootstrap std, lnZ_TI - R r ln2)"""
    gidx, gpau, glen = garr
    betas = np.linspace(0, 1, nsteps) ** power
    lw, Em = _ais(sig, gidx, gpau, glen, L, R, betas, nchains, seed)
    mx = lw.max(); est = mx + np.log(np.mean(np.exp(lw - mx)))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(200):
        s = lw[rng.integers(0, nchains, nchains)]; mx2 = s.max(); bs.append(mx2 + np.log(np.mean(np.exp(s - mx2))))
    ti = np.trapezoid(Em.mean(0), betas)
    return est, float(np.std(bs)), ti

def logG_bound(sig, garr, lam, beta=1.0, **kw):
    """MC estimate of 2 ln N - ln D (lower bound on ln G_sigma), with error estimate"""
    L1, L2 = tables(lam, beta)
    t, dt, tti = logZ(sig, garr, L1, 1, **kw)
    u, du, uti = logZ(sig, garr, L2, 2, **kw)
    return 2 * t - u, float(np.hypot(2 * dt, du)), 2 * tti - uti

# ---------------- parallel tempering + thermodynamic integration (robust cross-check) ----------------
@njit(cache=True)
def _sweep(p, E, b, a, gidx, gpau, glen, L, R, r):
    for j0 in range(r):
        j = np.random.randint(r); d = 0.0
        for t in range(glen[j]):
            i = gidx[j, t]; g = gpau[j, t]
            if R == 1: d += L[p[0, i] ^ g] - L[p[0, i]]
            elif a == 0: d += L[(p[0, i] ^ g) + 4 * p[1, i]] - L[p[0, i] + 4 * p[1, i]]
            else: d += L[p[0, i] + 4 * (p[1, i] ^ g)] - L[p[0, i] + 4 * p[1, i]]
        x = b * d
        acc = 1.0 / (1.0 + np.exp(-x)) if x > -50 else 0.0
        if np.random.random() < acc:
            for t in range(glen[j]): p[a, gidx[j, t]] ^= gpau[j, t]
            E += d
    return E

@njit(parallel=True, cache=True)
def _pt(sig, gidx, gpau, glen, L, R, betas, nsweep, nburn, nrep, seed):
    m = sig.shape[0]; r = gidx.shape[0]; K = betas.shape[0]
    Esum = np.zeros((nrep, K)); swaps = np.zeros((nrep, K))
    for c in prange(nrep):
        np.random.seed(seed + 104729 * c)
        P = np.zeros((K, R, m), np.uint8); E = np.zeros(K)
        for kk in range(K):
            for a in range(R):
                for i in range(m): P[kk, a, i] = sig[i]
                for j in range(r):
                    if np.random.random() < 0.5:
                        for t in range(glen[j]): P[kk, a, gidx[j, t]] ^= gpau[j, t]
            E[kk] = _energy(P[kk], R, L, m)
        cnt = 0
        for s in range(nsweep):
            for kk in range(K):
                for a in range(R):
                    E[kk] = _sweep(P[kk], E[kk], betas[kk], a, gidx, gpau, glen, L, R, r)
            for kk in range(K - 1):                      # neighbour swaps
                x = (betas[kk + 1] - betas[kk]) * (E[kk] - E[kk + 1])
                if x >= 0 or np.random.random() < np.exp(x):
                    tmp = P[kk].copy(); P[kk] = P[kk + 1]; P[kk + 1] = tmp
                    te = E[kk]; E[kk] = E[kk + 1]; E[kk + 1] = te
                    if s >= nburn: swaps[c, kk] += 1
            if s >= nburn:
                for kk in range(K): Esum[c, kk] += E[kk]
                cnt += 1
        for kk in range(K):
            Esum[c, kk] /= cnt; swaps[c, kk] /= cnt
    return Esum, swaps

def logZ_pt(sig, garr, L, R, ntemps=48, nsweep=3000, nburn=1000, nrep=2, seed=0, power=2.0):
    gidx, gpau, glen = garr
    betas = np.linspace(0, 1, ntemps) ** power
    Es, sw = _pt(sig, gidx, gpau, glen, L, R, betas, nsweep, nburn, nrep, seed)
    vals = [np.trapezoid(Es[i], betas) for i in range(nrep)]
    return float(np.mean(vals)), float(np.std(vals) / np.sqrt(max(nrep - 1, 1))), float(sw[:, :-1].mean(0).min())

def logG_bound_pt(sig, garr, lam, beta=1.0, **kw):
    L1, L2 = tables(lam, beta)
    t, dt, s1 = logZ_pt(sig, garr, L1, 1, **kw); u, du, s2 = logZ_pt(sig, garr, L2, 2, **kw)
    return 2 * t - u, float(np.hypot(2 * dt, du)), min(s1, s2)
