import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Sensitivity of the hardware-map conclusions to the T2 definition: scale the reported T2 by f = 1, 2, 3 (capped at 2 T1),
i.e. reported value = Ramsey T2* and echo T2 = f T2*. Origin Wukong: measured ratio T2echo/T2* = 13.78/4.51 = 3.06."""
import json, numpy as np, stim
from scipy.optimize import brentq
import storage as S
from smallr import make, from_stim_tableau
from load import DEVICES, QUAFU
POOL = []
for m, k in ((24, 12), (24, 6), (20, 5)):
    c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(80, 0)); POOL.append(((m, k), c))
def tau_c(c, T1, T2, e, t2q, d):
    lg = (1 - 4 * e / 3) ** (2 * d); f = lambda t: c.mu(tuple(S.lam_idle(t + 2 * d * t2q, T1, T2) * lg))[0] - .5
    if f(0.0) < 0: return 0.0
    hi = 3 * S.tau_limit(T1, T2); return brentq(f, 0.0, hi, xtol=2e-3 * T1) if f(hi) < 0 else hi
devs = {d["name"]: d for d in DEVICES + QUAFU}
wk = json.load(open(f'{REPO}/design/origin_calib_data/chip.json'))
devs["Wukong180"] = dict(name="Wukong180", vendor="Origin", T1=np.array([s['t1'] for s in wk['single_qubits'] if s['t1']]),
                         T2=np.array([s['t2'] for s in wk['single_qubits'] if s['t2']]), e2=np.array([1 - d['fidelity'] for d in wk['double_qubits'] if d['fidelity']]), t2q=100.0)
out = []
for name in ("weber", "Baihua", "Dongling", "ScQ-P21", "Wukong180", "ibm_kingston"):
    dv = devs[name]; T1 = float(np.nanmedian(dv["T1"])); T2r = float(np.nanmedian(dv["T2"])); e = float(np.median(dv["e2"])); t2q = dv["t2q"] / 1000
    for f in (1.0, 2.0, 3.0):
        if dv["vendor"] == "IBM" and f > 1: continue
        T2 = min(f * T2r, 2 * T1); tb = S.tau_bell(T1, T2); tl = S.tau_limit(T1, T2)
        best = max(((tau_c(c, T1, T2, 0, 0, 0), mk, c) for mk, c in POOL), key=lambda z: z[0])
        grid = np.array([0, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]); g = np.array([tau_c(best[2], T1, T2, x, t2q, 12) for x in grid]) - tb
        i = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
        es = float(grid[i[0]] + (grid[i[0]+1] - grid[i[0]]) * g[i[0]] / (g[i[0]] - g[i[0]+1])) if len(i) else (np.nan if g[0] <= 0 else 0.005)
        out.append(dict(device=name, f=f, T1=T1, T2=T2, e2q=e, gain_lim=tl / tb, gain_ideal=best[0] / tb, e_star=es))
        print(f"{name:12s} T2 x{f:.0f}: T2/T1 {T2/T1:.3f}  potential gain {tl/tb:.3f}  ideal code {best[0]/tb:.3f}  break-even e*(d=12) {es:.5f}  (median e2q {e:.4f})", flush=True)
json.dump(out, open("t2_sensitivity.json", "w"))
