"""Hardware model. Longest storage time tau with an exponentially growing learning advantage, per device.
Idle memory noise (Pauli-twirled T1/T2): lZ = exp(-tau/T1), lX = lY = exp(-tau/T2), T2 capped at 2 T1.
Coded memory: extra 2d layers (encode + decode) of 2-qubit gates; each contributes a single-qubit depolarizing
factor (1 - 4e/3) on every qubit (e = average gate infidelity), plus the gate time added to the idle time."""
import json, numpy as np, stim
from scipy.optimize import brentq
from .smallr import make, from_stim_tableau

def lam_idle(tau, T1, T2):
    T2 = min(T2, 2 * T1); return np.array([np.exp(-tau / T2), np.exp(-tau / T2), np.exp(-tau / T1)])   # (X, Y, Z)
def tau_limit(T1, T2):
    return brentq(lambda t: (lam_idle(t, T1, T2) ** 2).sum() - 1, 1e-9, 50 * T1)
def tau_bell(T1, T2):
    return brentq(lambda t: np.sqrt(np.prod(lam_idle(t, T1, T2))) - .5, 1e-9, 50 * T1)
def tau_bell_best(T1, T2):
    return brentq(lambda t: (lam_idle(t, T1, T2).sum() / 3) ** 1.5 - .5, 1e-9, 50 * T1)
CODES = None
def codes(seed=0):
    global CODES
    if CODES is None:
        rng_codes = []
        for m, k in ((16, 8), (16, 4), (24, 12), (24, 6), (20, 5)):
            for s in range(2):
                c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(80, s)); rng_codes.append(((m, k), c))
        CODES = rng_codes
    return CODES
def tau_code(T1, T2, e2q, t2q_us, d):
    lg = (1 - 4 * e2q / 3) ** (2 * d); best = (0.0, None)
    for (mk, c) in codes():
        f = lambda t: c.mu(tuple(lam_idle(t + 2 * d * t2q_us, T1, T2) * lg))[0] - .5
        if f(0.0) < 0: continue
        hi = 3 * tau_limit(T1, T2)
        t = brentq(f, 0.0, hi, xtol=1e-3 * T1) if f(hi) < 0 else hi
        if t > best[0]: best = (t, mk)
    return best
