"""Learning-memory calculator: one entry point from a code (and/or a device) to learning factors, bounds, thresholds and
storage times.  Exact where possible (r <= EXACT_R), otherwise conservative Monte Carlo lower bounds.

    evaluate(code, lam)            -> mu (exact) or certified-style bounds (MC lower; exact genie upper when available)
    threshold(code, family)        -> learning threshold (exact codes), family = 'depol' | ('bias', lZ) | ('device', T2/T1)
    device_report(T1, T2, e2q)     -> Bell / limit / random-code / coded storage times and design recommendations
"""
import numpy as np
from . import smallr, hardware
from .codes import params
from .bounds import mu_upper_genie, mu_lower_exact
EXACT_R = 22

def _letters_unpacked(tup, n, seed):
    (_, _), (lxx, lxz), (lzx, lzz) = tup; k = lxx.shape[0]; rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        b = rng.integers(0, 2, k); c = rng.integers(0, 2, k)
        if not (b.any() or c.any()): b[0] = 1
        out.append(((b @ lxx + c @ lzx) % 2, (b @ lxz + c @ lzz) % 2))
    return out

def bell_mu(lam):
    """uncoded Bell pairs: mu = sqrt(lX lY lZ)"""
    return float(np.sqrt(abs(np.prod(lam))))

def limit_kappa(lam):
    """kappa = (1 + sum lam^2)/2; growing advantage possible iff kappa > 1"""
    return float((1 + np.sum(np.square(lam))) / 2)

def evaluate(tup, lam, nsig=24, seed=0, beta=1.5, genie=True, mc_steps=20000, mc_chains=64, pt=True):
    m, k, r = params(tup); out = dict(m=m, k=k, r=r, lam=tuple(lam), bell=bell_mu(lam), kappa=limit_kappa(lam))
    if r <= EXACT_R:
        c = smallr.make(tup); L = c.letters(nsig, seed); c.prepare(L)
        mu, se = c.mu(lam); out.update(method='exact', mu=mu, se_letters=se)
        if genie: out['mu_upper_genie'] = mu_upper_genie(c, L, lam, nx=100, seed=seed)[0]
        out['mu_lower_cs'] = mu_lower_exact(c, L, lam, beta)
        return out
    from .mc import code_arrays, letter_paulis, logG_bound, logG_bound_pt
    garr = code_arrays(*tup[0]); rows = []
    for i, (x, z) in enumerate(_letters_unpacked(tup, nsig, seed + 7)):
        sig = letter_paulis(x, z)
        a, e, ti = logG_bound(sig, garr, lam, beta=beta, nsteps=mc_steps, nchains=mc_chains, seed=1000 + i)
        vals = [a, ti]
        if pt: vals.append(logG_bound_pt(sig, garr, lam, beta=beta, ntemps=64, nsweep=4000, nburn=1000, seed=i)[0])
        rows.append(vals)
    R = np.array(rows); cons = R.min(1); mu_l = float(np.exp(cons.mean() / k))
    out.update(method='mc-lower', mu_lower=mu_l, se=float(mu_l * cons.std() / np.sqrt(len(cons)) / k),
               estimator_spread=float((R.max(1) - R.min(1)).mean()),
               note='conservative per-letter minimum over AIS / TI / PT; reliable for sparse codes up to m ~ 150, beta <= 1.5')
    return out

def _lam_family(family, x):
    if family == 'depol': return (x, x, x)
    kind, p = family
    if kind == 'bias': return (x, x, p)
    if kind == 'device':          # x = tau / T1, p = T2 / T1
        a = np.exp(-x / p); return (a, a, np.exp(-x))
    raise ValueError(family)

def threshold(tup, family='depol', nsig=40, seed=0, it=14):
    """exact learning threshold (mu = 1/2) along a one-parameter noise family; for ('device', rho) returns tau*/T1"""
    m, k, r = params(tup)
    if r > EXACT_R: raise ValueError('threshold() is exact only for r <= %d; use evaluate() for MC bounds' % EXACT_R)
    c = smallr.make(tup); c.prepare(c.letters(nsig, seed), depol_only=(family == 'depol'))
    f = lambda x: c.mu(_lam_family(family, x))[0] - 0.5
    if family == 'depol': lo, hi, better_high = 0.3, 1.0, True
    elif family[0] == 'bias': lo, hi, better_high = 0.0, 1.0, True
    else: lo, hi, better_high = 0.0, 3.0, False
    if (f(hi) < 0 if better_high else f(lo) < 0): return float('nan')
    for _ in range(it):
        mid = (lo + hi) / 2
        if better_high: lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        else: lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2

DESIGN_RULES = dict(
    block='dense random blocks: m ~ 30-40 reach the depolarizing threshold to 1e-3; strong dephasing bias needs m ~ 100-500',
    depth='encoding depth for near-dense performance: all-to-all ~ 8-12 layers, 2D nearest-neighbour ~ 12-16, 1D ~ 24 (m <= 32)',
    qldpc='CSS qLDPC codes (bivariate bicycle) are worse than no code under dephasing bias; add one layer of single-qubit Cliffords',
    zero_rate='fixed-k codes (surface/XZZX) cannot give a growing advantage where the memory channel is antidegradable (Q = 0)')

def device_report(T1, T2, e2q=None, t2q_us=0.05, depths=(8, 12)):
    """storage times (same units as T1, T2) with a growing learning advantage"""
    out = dict(T1=T1, T2=T2, rho=T2 / T1, tau_bell=hardware.tau_bell(T1, T2), tau_limit=hardware.tau_limit(T1, T2))
    out['gain_limit'] = out['tau_limit'] / out['tau_bell']
    out['tau_ideal_random_code'] = hardware.tau_code(T1, T2, 0.0, 0.0, 0)[0]
    if e2q is not None:
        for d in depths:
            t, mk = hardware.tau_code(T1, T2, e2q, t2q_us, d); out['tau_coded_d%d' % d] = t; out['code_d%d' % d] = mk
        lo, hi = 0.0, 0.02                                  # break-even gate error at the largest depth
        for _ in range(12):
            mid = (lo + hi) / 2; t = hardware.tau_code(T1, T2, mid, t2q_us, depths[-1])[0]
            lo, hi = (mid, hi) if t > out['tau_bell'] else (lo, mid)
        out['e_breakeven_d%d' % depths[-1]] = lo
    out['advice'] = ('strong dephasing bias: use dense blocks or BB codes WITH a single-qubit Clifford layer' if T2 / T1 < 0.4
                     else 'weak bias: dense random blocks; structured qLDPC codes give little gain')
    return out
