import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Dephasing family lam = (a, a, 1): random stabilizer codes, exact mu_soft; threshold a* where mu = 1/2."""
import json, time, numpy as np, stim
from smallr import *
lam = lambda a: (a, a, 1.0)
def thr(c, lo=0.02, hi=0.7, it=12):
    f = lambda a: c.mu(lam(a))[0]
    if f(hi) < .5: return np.nan
    if f(lo) > .5: return lo
    for _ in range(it):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if f(mid) < .5 else (lo, mid)
    return (lo+hi)/2
if __name__ == '__main__':
  res = []
  for r in (8, 12, 16, 18):
      for R in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
          m = int(round(r/(1-R))); k = m - r
          if k < 2: continue
          for s in range(3 if r < 18 else 2):
              t0 = time.time(); c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(150, s))
              a_star = thr(c); mu3 = c.mu(lam(0.3))[0]
              res.append(dict(r=r, m=m, k=k, R=k/m, a_star=a_star, mu03=mu3)); json.dump(res, open("scan_bias.json", "w"), indent=1)
              print(f"r={r:2d} m={m:3d} k={k:3d} R={k/m:.3f}  a*={a_star:.4f}  mu(a=0.3)={mu3:.4f}  pred {(1.09)**(m/k)/2:.4f}  {time.time()-t0:.0f}s", flush=True)
