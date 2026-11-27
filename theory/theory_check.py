import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Check the analytic predictions against the exact data.
Uniform-syndrome approximation: G_sigma ~ T_sigma = sum_{g in S} lam(g sigma)^2 ; rigorous: G >= (sum A^2)^2 / sum q A^2.
Random-code (REM) prediction, depolarizing eta:  annealed phi = log2 kappa - R  (valid for R < R_max(eta) = H(pi) - 1),
frozen otherwise; mu_inf = 2^{phi/R}.  Annealed => mu_inf = kappa^{1/R} / 2  (saturates the AM bound)."""
import json, numpy as np
from scipy.optimize import brentq
h = lambda x: 0 if x in (0, 1) else -x*np.log2(x) - (1-x)*np.log2(1-x)
def phi_q(R, eta):
    xs = np.linspace(1e-6, 1-1e-6, 200001); s = (1-R) + np.vectorize(h)(xs) + xs*np.log2(3) - 2
    v = s + 2*xs*np.log2(eta); return v[s >= 0].max()
def mu_inf(R, eta): return 2 ** (phi_q(R, eta) / R)
def eta_inf(R): return brentq(lambda e: phi_q(R, e) + R, 0.5, 0.95)
def Rmax(eta):
    p = np.array([1, eta**2, eta**2, eta**2]); p /= p.sum(); return -(p*np.log2(p)).sum() - 1
B = json.load(open("scan2B_results.json"))
print("R_max(eta) (REM freezing):  eta=1/sqrt3:", round(Rmax(3**-.5), 4), " eta=0.60:", round(Rmax(0.6), 4))
print("\n mu(0.60): exact (median over codes) vs annealed kappa^(1/R)/2 vs REM (frozen-aware)")
kap = (1 + 3*.36)/2
rows = {}
for x in B: rows.setdefault((x["r"], x["m"]), []).append(x["mu60"])
for r in (12, 16, 18):
    for (rr, m), v in sorted(rows.items()):
        if rr != r: continue
        R = (m - r)/m
        print(f"  r={r:2d} m={m:3d} R={R:.3f}  exact={np.median(v):.4f}  annealed={kap**(1/R)/2:.4f}  REM={mu_inf(R,.6):.4f}")
print("\n asymptotic threshold eta*_inf(R) (REM) vs finite-r exact (r=18):")
th = {}
for x in B:
    if x["r"] == 18: th.setdefault(x["m"], []).append(x["eta_star"])
for m, v in sorted(th.items()):
    R = (m-18)/m
    if R > 0.3: print(f"  R={R:.3f}  eta*_inf={eta_inf(R):.4f}   exact r=18: {np.median(v):.4f}")
