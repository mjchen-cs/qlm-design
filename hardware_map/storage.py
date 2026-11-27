import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Longest storage time tau with an exponentially growing learning advantage, per device.
Idle memory noise (Pauli-twirled T1/T2): lZ = exp(-tau/T1), lX = lY = exp(-tau/T2), T2 capped at 2 T1.
Coded memory: extra 2d layers (encode + decode) of 2-qubit gates; each contributes a single-qubit depolarizing
factor (1 - 4e/3) on every qubit (e = average gate infidelity), plus the gate time added to the idle time."""
import sys, json, numpy as np, stim
sys.path.insert(0, f'{REPO}/theory')
from scipy.optimize import brentq
from smallr import make, from_stim_tableau
from load import DEVICES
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
if __name__ == "__main__":
    out = []
    for dev in DEVICES:
        T1 = np.nanmedian(dev["T1"]); T2 = np.nanmedian(dev["T2"]) if np.isfinite(np.nanmedian(dev["T2"])) else T1
        e2q = float(np.median(dev["e2"])); t2q = dev["t2q"] / 1000
        row = dict(device=dev["name"], vendor=dev["vendor"], T1=T1, T2=T2, T2_assumed=not np.isfinite(np.nanmedian(dev["T2"])), e2q=e2q,
                   tau_limit=tau_limit(T1, T2), tau_bell=tau_bell(T1, T2), tau_bell_best=tau_bell_best(T1, T2))
        for d in (0, 12, 24):
            t, mk = tau_code(T1, T2, e2q, t2q, d); row[f"tau_code_d{d}"] = t; row[f"code_d{d}"] = mk
        # per-qubit (idle only) distributions
        qs = []
        for a, b in zip(dev["T1"], dev["T2"] if dev["vendor"] == "IBM" else dev["T1"]):
            if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0: qs.append((tau_bell(a, b), tau_bell_best(a, b), tau_limit(a, b), a, b))
        row["per_qubit"] = qs; out.append(row)
        print(f"{dev['name']:14s} T1={T1:6.1f} T2={T2:6.1f}{'*' if row['T2_assumed'] else ' '} e2q={e2q:.4f} | tau (us): Bell {row['tau_bell']:6.1f}  "
              f"best-frame {row['tau_bell_best']:6.1f}  code d=0 {row['tau_code_d0']:6.1f} {row['code_d0']}  d=12 {row['tau_code_d12']:6.1f}  "
              f"d=24 {row['tau_code_d24']:6.1f}  limit {row['tau_limit']:6.1f}", flush=True)
    json.dump(out, open("storage.json", "w"), default=lambda o: o if not isinstance(o, np.generic) else o.item())
