import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""(1) Break-even 2-qubit gate error e*(d): coded memory (depth-d encode + decode) has the same storage time as bare Bell.
(2) Potential gain tau_limit/tau_Bell and achieved gain tau_code(d=0)/tau_Bell as functions of T2/T1."""
import json, numpy as np, stim
from scipy.optimize import brentq
import storage as S
from smallr import make, from_stim_tableau
from load import DEVICES
rng_codes = []
for m, k in ((24, 12), (24, 6), (20, 5), (24, 3)):
    c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(80, 0)); rng_codes.append(((m, k), c))
S.CODES = rng_codes
out = dict(breakeven=[], ratio=[])
for dev in DEVICES[:3] + DEVICES[3:4]:
    T1 = np.nanmedian(dev["T1"]); T2 = np.nanmedian(dev["T2"]) if dev["vendor"] == "IBM" else T1; t2q = dev["t2q"] / 1000
    tb = S.tau_bell(T1, T2)
    for d in (8, 12, 16, 24):
        g = lambda e: S.tau_code(T1, T2, e, t2q, d)[0] - tb
        e_star = brentq(g, 1e-5, 0.02, xtol=2e-5) if g(1e-5) > 0 and g(0.02) < 0 else np.nan
        out["breakeven"].append(dict(device=dev["name"], d=d, e_star=e_star, e_med=float(np.median(dev["e2"])),
                                     frac_below=float(np.mean(dev["e2"] < e_star)) if e_star == e_star else np.nan))
        print(f"{dev['name']:14s} d={d:2d}: break-even e2q* = {e_star:.5f}   (device median {np.median(dev['e2']):.4f}; "
              f"fraction of couplers below: {np.mean(dev['e2'] < e_star):.2f})", flush=True)
T1 = 100.0
for rho in (2.0, 1.5, 1.0, 0.75, 0.5, 0.3, 0.2, 0.1, 0.05):
    T2 = rho * T1; tb = S.tau_bell(T1, T2); tl = S.tau_limit(T1, T2); tc, mk = S.tau_code(T1, T2, 0.0, 0.0, 0)
    out["ratio"].append(dict(T2_over_T1=rho, lim=tl / tb, code=tc / tb, code_mk=mk))
    print(f"T2/T1={rho:4.2f}: potential gain tau_lim/tau_Bell = {tl/tb:.3f}; ideal random code (m<=24) achieves {tc/tb:.3f} {mk}", flush=True)
json.dump(out, open("breakeven.json", "w"), default=lambda o: o.item() if isinstance(o, np.generic) else o)
