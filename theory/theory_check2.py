import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import numpy as np, stim, json
from smallr import *
from theory_check import mu_inf, Rmax
# (1) rigorous Cauchy-Schwarz lower bound G >= T^2/U and the bound U <= T(1+D) on random codes
def parts(c, eta):
    tab = np.exp(np.log(eta)*np.arange(256)); f0 = tab[c._c0]
    q = wht(f0)/2**c.r; D = f0[1:].sum()   # D = sum_{g != I} |lam(g)| (depolarizing: lam > 0)
    out = []
    for w in c._cs:
        A = wht(tab[w])/2**c.r
        G = np.sum(A**2/q); T = 2**c.r*np.sum(A**2); U = 2**(2*c.r)*np.sum(q*A**2)
        out.append((np.log(G), np.log(T**2/U), np.log(T), np.log(T/(1+D))))
    o = np.array(out).mean(0)/c.k; return np.exp(o), D
print("(1) per-logical factors at eta=0.60: exact mu | C-S bound T^2/U | T | T/(1+D) | D")
for r, m in [(12, 24), (16, 32), (16, 48), (18, 36), (12, 72)]:
    T = stim.Tableau.random(m); c = make(from_stim_tableau(T, m-r)); c.prepare(c.letters(100), depol_only=True)
    (g, lb, t, tl), D = parts(c, 0.60)
    print(f"  r={r} m={m} R={(m-r)/m:.2f}:  {g:.4f} | {lb:.4f} | {t:.4f} | {tl:.4f} | D={D:.3f}")
# (2) rigorous window W(eta) and REM freezing rate
print("\n(2) window for the second-moment proof: R_low = log2(1+3eta)-1 < R < R_high = 2log2(1+3eta^2)-log2(1+3eta^4)-1 ; R_max = REM freezing")
Rl = lambda e: np.log2(1+3*e)-1; Rh = lambda e: 2*np.log2(1+3*e**2)-np.log2(1+3*e**4)-1
es = np.linspace(3**-.5, 2**(-2/3), 400)
print("  min over (1/sqrt3, 2^-2/3] of R_high - R_low:", round(min(Rh(e)-Rl(e) for e in es), 4))
for e in [3**-.5, 0.59, 0.60, 0.61, 0.62, 2**(-2/3)]:
    print(f"  eta={e:.4f}: window ({Rl(e):.3f}, {Rh(e):.3f})   R_max(REM)={Rmax(e):.3f}")
# (3) general Pauli channels on the threshold sphere: window nonempty iff nu*pi1 < 4
print("\n(3) on the sphere sum lam^2 = 1 (lX=lY=t, lZ=sqrt(1-2t^2)): nu*pi1 (<4 => proof applies)")
for t in [0, 0.1, 0.2, 0.3, 0.4, 3**-.5, 0.6, 0.65, 0.7]:
    z = np.sqrt(max(0, 1-2*t*t)); nu = 1+2*t+z; p1 = 1+2*t**4+z**4
    print(f"  lX=lY={t:.3f} lZ={z:.3f}: nu*pi1 = {nu*p1:.3f}")
