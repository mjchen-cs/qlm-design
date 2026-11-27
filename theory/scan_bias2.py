import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""lam = (t, t, lZ): thresholds t* (mu = 1/2) for repetition codes, random codes, bare Bell; theory threshold t_c = sqrt((1-lZ^2)/2)."""
import json, time, sys, numpy as np, stim
from smallr import *
def thr(c, lZ, lo=0.0, hi=0.9, it=12):
    f = lambda t: c.mu((t, t, lZ))[0]
    if f(hi) < .5: return np.nan
    for _ in range(it):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if f(mid) < .5 else (lo, mid)
    return (lo+hi)/2
def rep(n):
    return from_strings(["_"*i + "XX" + "_"*(n-i-2) for i in range(n-1)])
if __name__ == '__main__':
    res = []
    for lZ in (1.0, 0.98, 0.95, 0.90):
        tc = np.sqrt(max(1-lZ**2, 0)/2)
        bell = thr(make(([np.zeros((0,1),np.uint8)]*2, (np.array([[1]],np.uint8), np.array([[0]],np.uint8)), (np.array([[0]],np.uint8), np.array([[1]],np.uint8)))) if False else None, lZ) if False else None
        print(f"\nlZ={lZ}: theory threshold t_c = {tc:.4f}", flush=True)
        for n in (3, 5, 7, 9, 11, 13, 15, 17, 19):
            c = make(rep(n)); c.prepare(c.letters(256)); t = thr(c, lZ)
            res.append(dict(lZ=lZ, family="rep", m=n, k=1, t_star=t)); print(f"  repetition [[{n},1]]: t* = {t:.4f}", flush=True)
        for r in (12, 16):
            for R in (0.2, 0.3, 0.4, 0.5):
                m = int(round(r/(1-R))); k = m-r; ts = []
                for s in range(3):
                    c = make(from_stim_tableau(stim.Tableau.random(m), k)); c.prepare(c.letters(150, s)); ts.append(thr(c, lZ))
                res.append(dict(lZ=lZ, family="rand", r=r, m=m, k=k, R=k/m, t_star=ts))
                print(f"  random r={r} m={m} k={k} R={k/m:.2f}: t* = {np.round(ts,4)}", flush=True)
        json.dump(res, open("scan_bias2.json", "w"), indent=1)
