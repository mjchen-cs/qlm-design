"""Validation tests (each mirrors a check reported in the manuscript notes). Run: pytest -q"""
import itertools, numpy as np, stim, pytest
from learnmem import exact, smallr, window, circuit

def _brute(stabs, lx, lz, lam):
    m = len(stabs[0]); r, k = len(stabs), len(lx); lX, lY, lZ = lam
    p1 = np.array([(1+lX+lY+lZ)/4, (1+lX-lY-lZ)/4, (1-lX+lY-lZ)/4, (1-lX-lY+lZ)/4])
    gens = list(stabs) + list(lx) + list(lz); P = np.zeros((4 ** k, 2 ** r))
    for digs in itertools.product(range(4), repeat=m):
        E = stim.PauliString([int(d) for d in digs]); v = 0
        for j, g in enumerate(gens):
            if not E.commutes(g): v |= 1 << j
        P[v >> r, v & (2 ** r - 1)] += np.prod(p1[list(digs)])
    return P

def test_exact_vs_bruteforce():
    rng = np.random.default_rng(1)
    for m, k in [(4, 2), (5, 2)]:
        T = stim.Tableau.random(m); c = exact.code_from_tableau(T, k); lam = (0.6, 0.5, 0.7)
        a = exact.metrics(exact.joint_table(*c, lam), k); b = exact.metrics(_brute(*c, lam), k)
        assert max(abs(a[x] - b[x]) for x in a) < 1e-12

def test_smallr_vs_exact_including_negative_eigenvalues():
    for lam in [(0.6, 0.6, 0.6), (-0.6, -0.6, 0.6), (0.7, 0.5, 0.8)]:
        T = stim.Tableau.random(8); c = smallr.make(smallr.from_stim_tableau(T, 4)); c.prepare(c.all_letters())
        b = exact.metrics(exact.joint_table(*exact.code_from_tableau(T, 4), lam), 4)["mu"]
        assert abs(c.mu(lam)[0] - b) < 1e-12

def test_nc_reference_values():
    c = smallr.make(smallr.from_strings(["XX_", "_XX"])); c.prepare(c.all_letters())
    lo, hi = 0.0, 0.7
    for _ in range(30):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if c.mu((mid, mid, 1.0))[0] < .5 else (lo, mid)
    assert abs(lo - 0.3146) < 2e-3                     # three-qubit repetition code on (a, a, 1): NC value 0.31

def test_mld_sandwich():
    T = stim.Tableau.random(8); lam = (0.6, 0.6, 0.6); d = exact.metrics(exact.joint_table(*exact.code_from_tableau(T, 3), lam), 3)
    assert (1 - d["Pf"]) ** 2 - 1e-12 <= d["Kn"] <= 1 - d["Pf"] + 1e-12

def test_window_nonempty_above_sphere():
    rng = np.random.default_rng(0)
    for p in rng.dirichlet(np.ones(4) * 0.5, 400):
        l = (p[0]+p[1]-p[2]-p[3], p[0]-p[1]+p[2]-p[3], p[0]-p[1]-p[2]+p[3])
        if sum(x * x for x in l) <= 1: continue
        (lo, hi), _, _ = window.windows(*l); assert lo < hi

def test_circuit_level_zero_gate_noise_equals_exact():
    cm = circuit.CircuitMemory(8, 3, 4, seed=1); lam = (0.7, 0.6, 0.8)
    a = cm.mu_circuit(0.0, lam)["mu"]; b = exact.metrics(exact.joint_table(*exact.code_from_tableau(cm.U, 3), lam), 3)["mu"]
    assert abs(a - b) < 1e-12
