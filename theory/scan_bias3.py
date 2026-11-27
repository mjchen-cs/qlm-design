import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, stim, time
from smallr import *
from scan_bias2 import thr
res = []
for r, Rs in ((18, (0.25, 0.3, 0.35)), (20, (0.3,))):
    for lZ in (0.98, 0.95, 0.90):
        for R in Rs:
            m = int(round(r/(1-R))); k = m-r
            for s in range(2):
                t0 = time.time(); c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(120, s))
                t = thr(c, lZ); res.append(dict(lZ=lZ, r=r, m=m, k=k, R=k/m, t_star=t)); json.dump(res, open("scan_bias3.json", "w"), indent=1)
                print(f"lZ={lZ} r={r} m={m} k={k} R={k/m:.2f}: t* = {t:.4f}  ({time.time()-t0:.0f}s)", flush=True)
