import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""qLDPC constructions: hypergraph product (HGP) and bivariate bicycle (BB) codes -> (sx,sz) + logicals via stim"""
import numpy as np, stim, sys; sys.path.insert(0, f'{REPO}/theory')
def gf2_rank(A):
    A = A.copy() % 2; r = 0; rows, cols = A.shape
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if len(piv) == 0: continue
        p = r + piv[0]; A[[r, p]] = A[[p, r]]
        for i in range(rows):
            if i != r and A[i, c]: A[i] ^= A[r]
        r += 1
        if r == rows: break
    return r
def independent_rows(A):
    keep = []; cur = np.zeros((0, A.shape[1]), np.uint8)
    for i in range(A.shape[0]):
        t = np.vstack([cur, A[i]])
        if gf2_rank(t) > cur.shape[0]: keep.append(i); cur = t
    return A[keep]
def css(HX, HZ):
    """CSS code: X-checks HX, Z-checks HZ -> code tuple with logicals (via stim tableau completion)"""
    HX = independent_rows(HX.astype(np.uint8) % 2); HZ = independent_rows(HZ.astype(np.uint8) % 2)
    m = HX.shape[1]
    sx = np.vstack([HX, np.zeros_like(HZ)]); sz = np.vstack([np.zeros_like(HX), HZ])
    strs = []
    for a, b in zip(sx, sz):
        strs.append(stim.PauliString(''.join('_XZY'[int(x) | (int(z) << 1)] for x, z in zip(a, b))))
    T = stim.Tableau.from_stabilizers(strs, allow_underconstrained=True)
    r = len(strs)
    def xz(p):
        a = np.array([p[i] for i in range(m)]); return ((a == 1) | (a == 2)).astype(np.uint8), ((a == 2) | (a == 3)).astype(np.uint8)
    LX = [xz(T.x_output(j)) for j in range(r, m)]; LZ = [xz(T.z_output(j)) for j in range(r, m)]
    st = lambda L: (np.array([a for a, b in L]).reshape(len(L), m), np.array([b for a, b in L]).reshape(len(L), m))
    return (sx, sz), st(LX), st(LZ)
def hgp(H1, H2):
    m1, n1 = H1.shape; m2, n2 = H2.shape
    HX = np.hstack([np.kron(H1, np.eye(n2, dtype=int)), np.kron(np.eye(m1, dtype=int), H2.T)]) % 2
    HZ = np.hstack([np.kron(np.eye(n1, dtype=int), H2), np.kron(H1.T, np.eye(m2, dtype=int))]) % 2
    return css(HX, HZ)
def bb(l, mm, A, B):
    """Bravyi et al. bivariate bicycle: A, B = lists of terms ('x',p) or ('y',p); x = S_l (x) I_m, y = I_l (x) S_m"""
    S = lambda n: np.roll(np.eye(n, dtype=int), 1, axis=1)
    x = np.kron(S(l), np.eye(mm, dtype=int)); y = np.kron(np.eye(l, dtype=int), S(mm))
    M = lambda terms: sum(np.linalg.matrix_power(x if v == 'x' else y, p) for v, p in terms) % 2
    Am, Bm = M(A), M(B)
    return css(np.hstack([Am, Bm]), np.hstack([Bm.T, Am.T]))
def random_ldpc_H(mr, n, wc, rng):
    """random classical parity-check matrix with column weight wc"""
    H = np.zeros((mr, n), int)
    for j in range(n): H[rng.choice(mr, wc, replace=False), j] = 1
    return H
