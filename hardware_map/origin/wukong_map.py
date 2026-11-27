import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import sys, json, numpy as np, stim
sys.path.insert(0, f'{REPO}/hardware_map'); sys.path.insert(0, f'{REPO}/theory')
import storage as S
from smallr import make, from_stim_tableau
from scipy.optimize import brentq
c = json.load(open(f'{REPO}/design/origin_calib_data/chip.json'))
T1 = np.median([s['t1'] for s in c['single_qubits'] if s['t1']]); T2s = np.median([s['t2'] for s in c['single_qubits'] if s['t2']])
e = float(np.median([1 - d['fidelity'] for d in c['double_qubits'] if d['fidelity']])); t2q = 0.1   # us, CZ + 1q layer (fitted tau ~ 0.11 us)
POOL = []
for m, k in ((24, 12), (24, 6), (20, 5), (24, 3)):
    cc = make(from_stim_tableau(stim.Tableau.random(m), k)); cc.prepare(cc.letters(80, 0)); POOL.append(((m, k), cc))
def tau_c(cc, T1, T2, e, d):
    lg = (1 - 4 * e / 3) ** (2 * d); f = lambda t: cc.mu(tuple(S.lam_idle(t + 2 * d * t2q, T1, T2) * lg))[0] - .5
    if f(0.0) < 0: return 0.0
    hi = 3 * S.tau_limit(T1, T2); return brentq(f, 0.0, hi, xtol=2e-3 * T1) if f(hi) < 0 else hi
out = []
for label, T2 in (("T2* (chip.json)", T2s), ("T2echo (dashboard 13.78/4.51 x)", T2s * 13.78 / 4.51)):
    tb = S.tau_bell(T1, T2); tl = S.tau_limit(T1, T2)
    taus = [(tau_c(cc, T1, T2, 0, 0), mk, cc) for mk, cc in POOL]; ti, mk, cb = max(taus, key=lambda z: z[0])
    td = {d: tau_c(cb, T1, T2, e, d) for d in (8, 12, 24)}
    grid = np.array([0, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]); g = np.array([tau_c(cb, T1, T2, x, 12) for x in grid]) - tb
    i = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]; es = float(grid[i[0]] + (grid[i[0]+1]-grid[i[0]]) * g[i[0]] / (g[i[0]] - g[i[0]+1])) if len(i) else np.nan
    row = dict(label=label, T1=T1, T2=T2, e2q=e, tau_bell=tb, tau_ideal=ti, code=mk, tau_d=td, tau_lim=tl, e_star_d12=es); out.append(row)
    print(f"Wukong 180, {label}: T1 {T1:.1f} T2 {T2:.2f} (T2/T1 {T2/T1:.3f}) CZ err {e:.4f} | Bell {tb:.2f} us, ideal code {ti:.2f} {mk} (x{ti/tb:.2f}), "
          f"d8 {td[8]:.2f} d12 {td[12]:.2f} d24 {td[24]:.2f}, limit {tl:.2f} (x{tl/tb:.2f}) | break-even e*(d=12) = {es:.5f}", flush=True)
json.dump(out, open('origin/wukong_map.json', 'w'), default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
