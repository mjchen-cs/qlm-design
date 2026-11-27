import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, stim, time
from smallr import *
from scan_bias2 import thr
res = []
for lZ in (0.95, 0.98, 0.90):
    r = 22; m = 29; k = m - r
    t0 = time.time(); c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(100, 0))
    t = thr(c, lZ, it=10); res.append(dict(lZ=lZ, r=r, m=m, k=k, R=k/m, t_star=t)); json.dump(res, open("scan_bias4.json", "w"))
    print(f"lZ={lZ} r={r} m={m} k={k} R={k/m:.2f}: t* = {t:.4f} ({time.time()-t0:.0f}s)", flush=True)
