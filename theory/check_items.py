import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Numerical checks of the analytic arguments for items 1-3."""
import numpy as np, itertools
from biased_window import lam4, phi2, H, MUL
rng = np.random.default_rng(3)
def chan(p):
    return p[0]+p[1]-p[2]-p[3], p[0]-p[1]+p[2]-p[3], p[0]-p[1]-p[2]+p[3]
# item 3: lam_a = 0 => kappa <= 1  (sample channels on the faces lam_X = 0)
worst = 0
for _ in range(200000):
    p = rng.dirichlet(np.ones(4)*0.3); lX, lY, lZ = chan(p)
    if abs(lX) < 1e-3: worst = max(worst, lY**2 + lZ**2)
print("item 3: max lam_Y^2+lam_Z^2 over sampled channels with |lam_X|<1e-3:", round(worst, 4), "(<= 1 => kappa <= 1)")
# item 1: Phi2 <= H(pi) + log2(2kappa), strict unless Pauli unitary; and H(pi) > 1 when kappa > 1
gap_min = 1e9; Hmin = 9
for _ in range(20000):
    p = rng.dirichlet(np.ones(4)*0.5); l = chan(p); s = sum(x*x for x in l)
    if s <= 1: continue
    lam = lam4(*l); k2 = (lam**2).sum(); pi = lam**2/k2; f2, _ = phi2(lam, pi)
    gap_min = min(gap_min, H(pi) + np.log2(k2) - f2); Hmin = min(Hmin, H(pi))
print(f"item 1: min over sampled kappa>1 channels of [H(pi)+log2(2kappa)-Phi2] = {gap_min:.2e} (>0);  min H(pi) = {Hmin:.4f} (>1)")
for l in [(1,1,1), (1,-1,-1), (0.999,0.999,0.999)]:
    lam = lam4(*l); k2 = (lam**2).sum(); pi = lam**2/k2; f2, _ = phi2(lam, pi)
    print(f"   lam={l}: H(pi)+log2(2kappa)-Phi2 = {H(pi)+np.log2(k2)-f2:.2e}")
# item 2: Fourier bound |sum_{x,y} h(x)h(y)(-1)^<x,y>| <= 2^m sum_x h(x)^2 for arbitrary h on m-qubit Paulis (small m, exact)
def symp(a, b):  # a,b in 0..3 encoded x+2z
    return ((a & 1) * (b >> 1) + (a >> 1) * (b & 1)) & 1
for m in (2, 3, 4):
    P = np.array(list(itertools.product(range(4), repeat=m)))
    S = np.array([[(-1)**(sum(symp(a, b) for a, b in zip(x, y)) % 2) for y in P] for x in P], float)
    ev = np.linalg.eigvalsh(S); worst = 0
    for _ in range(200):
        h = np.abs(rng.normal(size=len(P))) * (rng.random(len(P)) < .5)
        worst = max(worst, abs(h @ S @ h) / (2**m * (h @ h)))
    print(f"item 2: m={m}: eigenvalues of symplectic Fourier matrix = +-{np.abs(ev).max():.1f} (=2^m={2**m}); max |h S h|/(2^m h.h) = {worst:.3f} <= 1")
