import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""(A) level-2 concatenated codes; (B) random stabilizer codes with fixed number of stabilizers r and growing m.
Achievable threshold eta*: mu_soft = 1/2 under depolarizing noise.  Results -> scan2_results.json"""
import json, time, sys, numpy as np, stim
from smallr import *
OUT = "scan2_results.json"; res = []
def run(name, fam, tup, nsig=200, seed=0, **kw):
    t0 = time.time(); c = make(tup); c.prepare(c.letters(nsig, seed), depol_only=True)
    e = threshold(c, depol, it=13); mu60, se = c.mu(depol(0.60))
    res.append(dict(name=name, family=fam, m=c.m, k=c.k, r=c.r, eta_star=e, mu60=mu60, se60=se, **kw))
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"{name:26s} m={c.m:3d} k={c.k:3d} r={c.r:2d}  eta*={e:.4f}  mu(0.60)={mu60:.4f}±{se:.4f}  {time.time()-t0:.0f}s", flush=True)

C = {f"[[{n},{n-2},2]]": from_strings(["X" * n, "Z" * n]) for n in (4, 6, 8)}
if "A" in sys.argv[1:] or len(sys.argv) == 1:
    for n, t in C.items(): run(n, "level1", t)
    G = [[1] * 32] + [[(j >> i) & 1 for j in range(32)] for i in range(5)]
    run("[[32,20,4]] RM", "level1", from_strings(["".join("X" if v else "_" for v in g) for g in G] + ["".join("Z" if v else "_" for v in g) for g in G]))
    for a in C:
        for b in C:
            tup = concatenate(C[a], C[b]); r = tup[0][0].shape[0]
            if r <= 20: run(f"{a} in, {b} out", "concat2", tup, nsig=150)
if "B" in sys.argv[1:] or len(sys.argv) == 1:
    for r in (4, 6, 8, 10, 12, 14, 16, 18):
        ms = sorted({r + 2, r + 4, 2 * r, 3 * r, 4 * r, 6 * r, 8 * r} | ({10 * r} if 10 * r <= 160 else set()))
        for m in [x for x in ms if x <= 160]:
            for s in range(4 if r <= 14 else 2):
                T = stim.Tableau.random(m); run(f"rand r={r} #{s}", f"rand_r{r}", from_stim_tableau(T, m - r), seed=s)
