import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""All devices (IBM, Google, Quafu): storage-time thresholds for bare Bell, best-frame Bell, ideal random code, coded memory
with encoding depth d (device median gate error), and the break-even 2-qubit gate error at d = 12."""
import json, numpy as np, stim, time
from scipy.optimize import brentq
import storage as S
from smallr import make, from_stim_tableau
from load import DEVICES, QUAFU
POOL = []
for m, k in ((24, 12), (24, 6), (20, 5), (24, 3)):
    c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(80, 0)); POOL.append(((m, k), c))
def tau_c(c, T1, T2, e, t2q, d):
    lg = (1 - 4 * e / 3) ** (2 * d)
    f = lambda t: c.mu(tuple(S.lam_idle(t + 2 * d * t2q, T1, T2) * lg))[0] - .5
    if f(0.0) < 0: return 0.0
    hi = 3 * S.tau_limit(T1, T2)
    return brentq(f, 0.0, hi, xtol=2e-3 * T1) if f(hi) < 0 else hi
out = []
for dev in DEVICES + QUAFU:
    t0 = time.time()
    T1 = float(np.nanmedian(dev["T1"])); T2raw = np.nanmedian(dev["T2"]) if np.isfinite(dev["T2"]).any() else np.nan
    T2 = float(T2raw) if np.isfinite(T2raw) else T1; e = float(np.median(dev["e2"])) if len(dev["e2"]) else np.nan; t2q = dev["t2q"] / 1000
    row = dict(device=dev["name"], vendor=dev["vendor"], date=dev.get("date", "2026-11-25" if dev["vendor"] == "IBM" else "~2021 (Cirq dataset)"),
               nq=len(dev["T1"]), T1=T1, T2=T2, T2_assumed=not np.isfinite(T2raw), e2q=e,
               tau_bell=S.tau_bell(T1, T2), tau_best=S.tau_bell_best(T1, T2), tau_lim=S.tau_limit(T1, T2))
    taus = [(tau_c(c, T1, T2, 0, 0, 0), mk, c) for mk, c in POOL]; t_ideal, mk, cbest = max(taus, key=lambda z: z[0])
    row.update(tau_ideal=t_ideal, code=list(mk))
    if e == e:
        for d in (8, 12, 24): row[f"tau_d{d}"] = tau_c(cbest, T1, T2, e, t2q, d)
        grid = np.array([0, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1.2e-2, 2e-2]); g = np.array([tau_c(cbest, T1, T2, x, t2q, 12) for x in grid]) - row["tau_bell"]
        i = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
        row["e_star_d12"] = float(grid[i[0]] + (grid[i[0]+1] - grid[i[0]]) * g[i[0]] / (g[i[0]] - g[i[0]+1])) if len(i) else (np.nan if g[0] <= 0 else float(">0.02" == 0))
        row["frac_couplers_below_e_star"] = float(np.mean(dev["e2"] < row["e_star_d12"])) if row["e_star_d12"] == row["e_star_d12"] else np.nan
    out.append(row)
    fmt = lambda k: f"{row[k]:6.1f}" if k in row else "   -  "
    print(f"{dev['name']:13s} T1 {T1:6.1f} T2 {T2:6.1f}{'*' if row['T2_assumed'] else ' '} e2q {e:.4f} | Bell {fmt('tau_bell')} best {fmt('tau_best')} "
          f"ideal-code {fmt('tau_ideal')} {tuple(mk)} d8 {fmt('tau_d8')} d12 {fmt('tau_d12')} d24 {fmt('tau_d24')} limit {fmt('tau_lim')} | "
          f"e*(d=12) {row.get('e_star_d12', float('nan')):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open("devices_all.json", "w"), default=lambda o: o.item() if isinstance(o, np.generic) else o)
# potential gain vs T2/T1 (ideal codes)
ratio = []
for rho in (2.0, 1.0, 0.7, 0.5, 0.3, 0.2, 0.12, 0.08, 0.05):
    tb = S.tau_bell(100, 100 * rho); tl = S.tau_limit(100, 100 * rho); tc = max(tau_c(c, 100, 100 * rho, 0, 0, 0) for _, c in POOL)
    ratio.append(dict(rho=rho, lim=tl / tb, code=tc / tb)); print(f"T2/T1={rho:4.2f}: tau_lim/tau_Bell {tl/tb:.3f}, ideal random code (m<=24) {tc/tb:.3f}", flush=True)
json.dump(dict(devices=out, ratio=ratio), open("devices_all.json", "w"), default=lambda o: o.item() if isinstance(o, np.generic) else o)
