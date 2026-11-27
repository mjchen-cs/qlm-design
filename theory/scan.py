import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Scan: thresholds eta*_mu (mu_soft = 1/2, achievable growth) and eta*_K (K = 1, converse) and, on a grid of
depolarizing fidelities, P_fail / log2K / mu for structured codes and random stabilizer codes at fixed rate."""
import json, sys, time, numpy as np, stim
from exact_codes import *

GRID = [0.58, 0.60, 0.63, 0.66, 0.70, 0.75]
OUT = "scan_results.json"; res = []

def run(name, fam, code, k, it=12):
    t0 = time.time()
    ev = lambda e: metrics(joint_table(*code, depol(e)), k)
    em = bisect(lambda e: ev(e)["mu"], 0.5, it=it)
    eK = bisect(lambda e: ev(e)["log2K"], 0.0, it=it)
    grid = {}; viol = 0.0
    for e in GRID:
        d = ev(e); grid[e] = d
        viol = max(viol, (1 - d["Pf"]) ** 2 - d["Kn"], d["Kn"] - (1 - d["Pf"]))   # theorem check (<= 0)
    m = len(code[0][0]) if code[0] else len(code[1][0])
    res.append(dict(name=name, family=fam, m=m, k=k, eta_mu=em, eta_K=eK, grid=grid, bound_violation=viol))
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"{name:22s} m={m:2d} k={k:2d}  eta*_mu={em:.4f}  eta*_K={eK:.4f}  Pf(.63)={grid[0.63]['Pf']:.3f} "
          f"mu(.63)={grid[0.63]['mu']:.3f}  viol={viol:.1e}  {time.time()-t0:.0f}s", flush=True)

def css(hx, hz):
    m = len(hx[0]); s = []
    for row in hx: s.append("".join("X" if c else "_" for c in row))
    for row in hz: s.append("".join("Z" if c else "_" for c in row))
    return s

if __name__ == "__main__":
    # structured
    run("bare qubit", "bare", ([], [stim.PauliString("X")], [stim.PauliString("Z")]), 1)
    for m in [4, 6, 8, 10, 12]:
        run(f"[[{m},{m-2},2]]", "C2", code_from_stabilizers(["X" * m, "Z" * m]), m - 2)
    run("[[5,1,3]]", "perfect", code_from_stabilizers(["XZZX_", "_XZZX", "X_XZZ", "ZX_XZ"]), 1)
    H3 = [[(j >> i) & 1 for j in range(1, 8)] for i in range(3)]
    run("[[7,1,3]] Steane", "Hamming", code_from_stabilizers(css(H3, H3)), 1)
    H4 = [[(j >> i) & 1 for j in range(1, 16)] for i in range(4)]
    run("[[15,7,3]] Hamming", "Hamming", code_from_stabilizers(css(H4, H4)), 7)
    G = [[1] * 16] + [[(j >> i) & 1 for j in range(16)] for i in range(4)]
    run("[[16,6,4]] RM", "RM", code_from_stabilizers(css(G, G)), 6)
    # random stabilizer codes at fixed rate
    plan = {0.25: [(4, 20), (8, 20), (12, 10), (16, 6)],
            0.5:  [(4, 20), (6, 20), (8, 20), (10, 12), (12, 8), (14, 4), (16, 3)],
            0.75: [(4, 20), (8, 16), (12, 4)]}
    rng_seed = 0
    for R, lst in plan.items():
        for m, n in lst:
            k = int(round(R * m))
            for t in range(n):
                rng_seed += 1
                T = stim.Tableau.random(m)
                run(f"rand R={R} #{t}", f"rand{R}", code_from_tableau(T, k), k, it=12 if m + k <= 20 else 10)
