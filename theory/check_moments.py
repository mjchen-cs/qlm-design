import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Item: exact moment lemma under uniformly random Clifford encoding (Monte Carlo, m=3)."""
import numpy as np, stim, itertools
rng = np.random.default_rng(0); m, k = 3, 1; r = m - k; N = 150000
pauli = lambda s: stim.PauliString(s)
P0 = pauli("XY_"); P1 = pauli("ZZ_"); P2 = pauli("Z_X")   # P0,P1 commute? check
comm = lambda a, b: a.commutes(b)
print("P0,P1 commute:", comm(P0, P1), "  P0,P2 commute:", comm(P0, P2))
def key(p): return str(p)[1:]
cS = cC = cPair_c = cPair_a = 0
for _ in range(N):
    T = stim.Tableau.random(m)
    gens = [T.z_output(j) for j in range(k, m)]
    S = set()
    for bits in itertools.product([0, 1], repeat=r):
        g = stim.PauliString(m)
        for b, h in zip(bits, gens):
            if b: g *= h
        S.add(key(g))
    sig = T.x_output(0)
    C = set()
    for s in S:
        C.add(key(sig * stim.PauliString(s)))
    cS += key(P0) in S; cC += key(P0) in C
    cPair_c += (key(P0) in C) and (key(P1) in C); cPair_a += (key(P0) in C) and (key(P2) in C)
se = lambda c: np.sqrt(c) / N
print(f"(a) Pr[P in S]        MC {cS/N:.5f} ± {se(cS):.5f}   formula {(2**r-1)/(4**m-1):.5f}")
print(f"(b) Pr[P in sigma S]  MC {cC/N:.5f} ± {se(cC):.5f}   formula {2**r/(4**m-1):.5f}")
print(f"(c) commuting pair    MC {cPair_c/N:.5f} ± {se(cPair_c):.5f}   formula {2**r*(2**r-1)/((4**m-1)*(4**m/2-2)):.5f}")
print(f"(c) anticommuting pair MC {cPair_a/N:.5f}   formula 0")
