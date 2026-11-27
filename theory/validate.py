import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import itertools, numpy as np, stim
from exact_codes import *

def brute(stabs, lx, lz, lam):
    m = len(stabs[0]); r, k = len(stabs), len(lx); lX, lY, lZ = lam
    p1 = np.array([(1+lX+lY+lZ)/4, (1+lX-lY-lZ)/4, (1-lX+lY-lZ)/4, (1-lX-lY+lZ)/4])  # I X Y Z
    gens = list(stabs) + list(lx) + list(lz)
    P = np.zeros((4 ** k, 2 ** r))
    for digs in itertools.product(range(4), repeat=m):
        E = stim.PauliString([int(d) for d in digs])
        v = 0
        for j, g in enumerate(gens):
            if not E.commutes(g): v |= 1 << j
        P[v >> r, v & (2 ** r - 1)] += np.prod(p1[list(digs)])
    return P

rng = np.random.default_rng(1); worst = 0
for m, k in [(3, 1), (4, 2), (5, 2), (5, 1), (6, 3)]:
    for t in range(3):
        T = stim.Tableau.random(m); c = code_from_tableau(T, k)
        lam = tuple(rng.uniform(0.2, 0.9, 3))
        if min(1+lam[0]-lam[1]-lam[2], 1-lam[0]+lam[1]-lam[2], 1-lam[0]-lam[1]+lam[2]) < 0: continue
        a = metrics(joint_table(*c, lam), k); b = metrics(brute(*c, lam), k)
        worst = max(worst, max(abs(a[x] - b[x]) for x in a))
print("fast vs brute force, max deviation:", worst)
c = code_from_stabilizers(["XXXX", "ZZZZ"])
for eta, ref in [(0.60, 0.4559726312488402), (0.63, 0.49971036548021075)]:
    print("[[4,2,2]] eta", eta, "mu", metrics(joint_table(*c, depol(eta)), 2)["mu"], "ref (NC code)", ref)
# unencoded single qubit: K = kappa, mu = eta^{3/2}
c = ([], [stim.PauliString("X")], [stim.PauliString("Z")])
d = metrics(joint_table(*c, depol(0.7)), 1); print("bare qubit eta=.7: 2^log2K", 2**d["log2K"], "kappa", (1+3*.49)/2, "mu", d["mu"], .7**1.5)
