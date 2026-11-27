import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import numpy as np
from biased_window import windows
# all Pauli channels: p = (pI,pX,pY,pZ) >= 0;  lX = pI+pX-pY-pZ, lY = pI-pX+pY-pZ, lZ = pI-pX-pY+pZ
rng = np.random.default_rng(0); n_in = n_ok = 0; bad = []
for p in rng.dirichlet(np.ones(4), 8000):
    lX, lY, lZ = p[0]+p[1]-p[2]-p[3], p[0]-p[1]+p[2]-p[3], p[0]-p[1]-p[2]+p[3]
    s = lX**2+lY**2+lZ**2
    if s <= 1: continue
    n_in += 1
    (lo, hi), _, _ = windows(lX, lY, lZ)
    if lo < hi: n_ok += 1
    else: bad.append((s, lX, lY, lZ))
print(f"Pauli channels with sum lam^2 > 1 (random sample): {n_in};  window nonempty: {n_ok}  ({100*n_ok/n_in:.3f}%)")
if bad:
    bad = np.array(bad); print("failures: min sum lam^2 =", bad[:,0].min().round(4), " examples:", np.round(bad[:5], 3))
