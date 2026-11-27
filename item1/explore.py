import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/item1')
import numpy as np, stim, time
from smallr import *
from brickwork import *
def mu_and_bound(c, lam):
    lam = np.asarray(lam, float); tabs = [lam[i] ** np.arange(256) for i in range(3)]
    f = lambda cc: tabs[0][cc[0]] * tabs[1][cc[1]] * tabs[2][cc[2]]
    q = wht(f(c._c0)) / 2**c.r; ok = q > 1e-300; lg = []; lb = []
    for cc in c._cs:
        A = wht(f(cc)) / 2**c.r; G = np.sum(A[ok]**2 / q[ok]); T = 2**c.r * np.sum(A**2); U = 2**(2*c.r) * np.sum(q * A**2)
        lg.append(np.log(G)); lb.append(np.log(T*T/U))
    return np.exp(np.mean(lg)/c.k), np.exp(np.mean(lb)/c.k)
if __name__ == "__main__":
  rng = np.random.default_rng(0)
  for lamname, lam, m, k in [("depol 0.60", (0.6,0.6,0.6), 32, 16), ("bias (0.30,0.30,0.95)", (0.3,0.3,0.95), 24, 6)]:
      print(f"\n{lamname}, m={m}, k={k}:   depth: exact mu (median of 3) | T^2/U bound")
      for d in (2, 4, 6, 8, 12, 'dense'):
          ex_, bd = [], []
          for s in range(3):
              T = stim.Tableau.random(m) if d == 'dense' else brickwork_tableau(m, d, rng)
              c = make(code_from_positions(T, data_positions(m, k))); c.prepare(c.letters(80, s))
              a, b = mu_and_bound(c, lam); ex_.append(a); bd.append(b)
          print(f"   d={str(d):>5s}:  {np.median(ex_):.4f} | {np.median(bd):.4f}", flush=True)
