import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Add Google Willow (105 qubits) to the processor benchmark, from published values (Acharya et al., Nature 638, 920 (2025)):
mean T1 = 68 us, T2,CPMG = 89 us (main text); CZ error = 2.8e-3 (CZ) + 5.5e-4 (crosstalk) + 2.0e-4 (leakage) = 3.55e-3, the component
errors of the same-generation 72-qubit processor (Table S4), used because the 105-qubit values are given only graphically; 2q gate 32 ns."""
import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))
import json, numpy as np, stim
from scipy.optimize import brentq
import storage as S
from smallr import make, from_stim_tableau
POOL = []
for m, k in ((24, 12), (24, 6), (20, 5), (24, 3)):
    c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(80, 0)); POOL.append(((m, k), c))
def tau_c(c, T1, T2, e, t2q, d):
    lg = (1 - 4 * e / 3) ** (2 * d)
    f = lambda t: c.mu(tuple(S.lam_idle(t + 2 * d * t2q, T1, T2) * lg))[0] - .5
    if f(0.0) < 0: return 0.0
    hi = 3 * S.tau_limit(T1, T2)
    return brentq(f, 0.0, hi, xtol=2e-3 * T1) if f(hi) < 0 else hi
T1, T2, e, t2q = 68.0, 89.0, 3.55e-3, 0.032
row = dict(device='Willow', vendor='Google', date='2024 (published)', nq=105, T1=T1, T2=T2, T2_assumed=False, e2q=e,
           tau_bell=S.tau_bell(T1, T2), tau_best=S.tau_bell_best(T1, T2), tau_lim=S.tau_limit(T1, T2))
taus = [(tau_c(c, T1, T2, 0, 0, 0), mk, c) for mk, c in POOL]; t_ideal, mk, cbest = max(taus, key=lambda z: z[0]); row.update(tau_ideal=t_ideal, code=list(mk))
for d in (8, 12, 24): row[f'tau_d{d}'] = tau_c(cbest, T1, T2, e, t2q, d)
grid = np.array([0, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3]); g = np.array([tau_c(cbest, T1, T2, x, t2q, 12) for x in grid]) - row['tau_bell']
i = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
row['e_star_d12'] = float(grid[i[0]] + (grid[i[0] + 1] - grid[i[0]]) * g[i[0]] / (g[i[0]] - g[i[0] + 1])) if len(i) else float('nan')
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
D = json.load(open('devices_all.json')); D['devices'] = [r for r in D['devices'] if r['device'] != 'Willow'] + [row]
json.dump(D, open('devices_all.json', 'w'), default=lambda o: o.item() if isinstance(o, np.generic) else o)
