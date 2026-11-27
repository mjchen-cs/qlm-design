import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Bias-tailored random CSS codes: r_x random X-checks (detect Z errors) + r_z random Z-checks (detect X/Y errors)."""
import sys; sys.path.insert(0, f'{REPO}/theory')
import numpy as np, time
from smallr import *
from scan_bias2 import thr
def nullspace_rows(H):
    """basis of {v : H v = 0} over GF(2)"""
    from code_thresholds_like import nullspace
    return nullspace(H)
def gf2_null(M):
    M = M.copy() % 2; rows, cols = M.shape; piv = []; r = 0
    for c in range(cols):
        p = np.nonzero(M[r:, c])[0] if r < rows else []
        if len(p) == 0: continue
        p = p[0] + r; M[[r, p]] = M[[p, r]]
        for i in range(rows):
            if i != r and M[i, c]: M[i] ^= M[r]
        piv.append(c); r += 1
        if r == rows: break
    free = [c for c in range(cols) if c not in piv]; B = []
    for f in free:
        v = np.zeros(cols, np.uint8); v[f] = 1
        for i, c in enumerate(piv):
            if M[i, f]: v[c] = 1
        B.append(v)
    return np.array(B, np.uint8)
def random_css(m, rx, rz, rng):
    while True:
        Hz = rng.integers(0, 2, (rz, m)).astype(np.uint8)
        N = gf2_null(Hz)                       # X-checks must be orthogonal to Z-checks
        Hx = (rng.integers(0, 2, (rx, N.shape[0])) @ N % 2).astype(np.uint8)
        strs = ["".join("X" if v else "_" for v in row) for row in Hx] + ["".join("Z" if v else "_" for v in row) for row in Hz]
        try:
            tup = from_strings(strs); c = make(tup)
            if c.r == rx + rz: return c
        except Exception:
            pass
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for lZ, m, k in [(0.95, 24, 6), (0.95, 26, 8), (0.90, 26, 8), (0.98, 24, 6)]:
        r = m - k
        print(f"\nlZ={lZ} m={m} k={k} (r={r}); fully random r={r} reference from earlier scans ~ "
              f"{ {0.95: 0.260, 0.90: 0.327, 0.98: 0.227}[lZ] }", flush=True)
        for rz in (0, 2, 4, 6, 9):
            ts = []
            for s in range(2):
                t0 = time.time(); c = random_css(m, r - rz, rz, rng); c.prepare(c.letters(100, s)); ts.append(thr(c, lZ, it=10))
            print(f"   CSS r_x={r-rz:2d} r_z={rz}: t* = {np.round(ts,4)}  ({time.time()-t0:.0f}s each)", flush=True)
