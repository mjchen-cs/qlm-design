"""Code constructions. Every constructor returns a code tuple ((sx, sz), (lxx, lxz), (lzx, lzz)) of binary arrays:
stabilizer generators (r x m) and logical X / Z operators (k x m), as used by smallr.make and the bounds/MC modules."""
import numpy as np, stim
from .smallr import from_stim_tableau, check

def params(tup):
    """(m, k, r)"""
    return tup[0][0].shape[1], tup[1][0].shape[0], tup[0][0].shape[0]

def random_code(m, k, seed=0):
    """random Clifford (dense) stabilizer code [[m, k]]"""
    np.random.seed(seed); return from_stim_tableau(stim.Tableau.random(m), k)

# ---------------- CSS / qLDPC ----------------
def _rank(A):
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

def _independent_rows(A):
    keep = []; cur = np.zeros((0, A.shape[1]), np.uint8)
    for i in range(A.shape[0]):
        t = np.vstack([cur, A[i]])
        if _rank(t) > cur.shape[0]: keep.append(i); cur = t
    return A[keep]

def css(HX, HZ):
    """CSS code from X-check and Z-check matrices (dependent rows removed; logicals completed with stim)"""
    HX = _independent_rows(np.asarray(HX, np.uint8) % 2); HZ = _independent_rows(np.asarray(HZ, np.uint8) % 2)
    m = HX.shape[1]; sx = np.vstack([HX, np.zeros_like(HZ)]); sz = np.vstack([np.zeros_like(HX), HZ])
    strs = [stim.PauliString(''.join('_XZY'[int(x) | (int(z) << 1)] for x, z in zip(a, b))) for a, b in zip(sx, sz)]
    T = stim.Tableau.from_stabilizers(strs, allow_underconstrained=True); r = len(strs)
    def xz(p):
        a = np.array([p[i] for i in range(m)]); return ((a == 1) | (a == 2)).astype(np.uint8), ((a == 2) | (a == 3)).astype(np.uint8)
    LX = [xz(T.x_output(j)) for j in range(r, m)]; LZ = [xz(T.z_output(j)) for j in range(r, m)]
    st = lambda L: (np.array([a for a, b in L]).reshape(len(L), m), np.array([b for a, b in L]).reshape(len(L), m))
    return (sx, sz), st(LX), st(LZ)

def hgp(H1, H2):
    """hypergraph product of two classical parity-check matrices"""
    H1, H2 = np.asarray(H1, int), np.asarray(H2, int); m1, n1 = H1.shape; m2, n2 = H2.shape
    HX = np.hstack([np.kron(H1, np.eye(n2, dtype=int)), np.kron(np.eye(m1, dtype=int), H2.T)]) % 2
    HZ = np.hstack([np.kron(np.eye(n1, dtype=int), H2), np.kron(H1.T, np.eye(m2, dtype=int))]) % 2
    return css(HX, HZ)

def bb(l, mm, A, B):
    """bivariate bicycle code (Bravyi et al., Nature 627, 778 (2024)); A, B: lists of ('x', p) / ('y', p) monomials"""
    S = lambda n: np.roll(np.eye(n, dtype=int), 1, axis=1)
    x = np.kron(S(l), np.eye(mm, dtype=int)); y = np.kron(np.eye(l, dtype=int), S(mm))
    M = lambda terms: sum(np.linalg.matrix_power(x if v == 'x' else y, p) for v, p in terms) % 2
    Am, Bm = M(A), M(B)
    return css(np.hstack([Am, Bm]), np.hstack([Bm.T, Am.T]))

X_, Y_ = 'x', 'y'
BB_FAMILY = {   # Table 1 of Bravyi et al. 2024
    '[[72,12,6]]':   (6, 6,   [(X_, 3), (Y_, 1), (Y_, 2)], [(Y_, 3), (X_, 1), (X_, 2)]),
    '[[90,8,10]]':   (15, 3,  [(X_, 9), (Y_, 1), (Y_, 2)], [(Y_, 0), (X_, 2), (X_, 7)]),
    '[[108,8,10]]':  (9, 6,   [(X_, 3), (Y_, 1), (Y_, 2)], [(Y_, 3), (X_, 1), (X_, 2)]),
    '[[144,12,12]]': (12, 6,  [(X_, 3), (Y_, 1), (Y_, 2)], [(Y_, 3), (X_, 1), (X_, 2)]),
    '[[288,12,18]]': (12, 12, [(X_, 3), (Y_, 2), (Y_, 7)], [(Y_, 3), (X_, 1), (X_, 2)]),
}
BB_SMALL = {    # small weight-6 BB codes used for exact comparisons (r <= 22)
    '[[18,4]]': (3, 3, [(X_, 0), (X_, 1), (X_, 2)], [(X_, 0), (X_, 1), (Y_, 1)]),
    '[[18,8]]': (3, 3, [(X_, 0), (X_, 1), (X_, 2)], [(X_, 0), (Y_, 1), (Y_, 2)]),
    '[[24,4]]': (4, 3, [(X_, 0), (Y_, 1), (Y_, 2)], [(X_, 1), (Y_, 1), (Y_, 2)]),
    '[[24,8]]': (4, 3, [(X_, 0), (Y_, 1), (Y_, 2)], [(X_, 2), (Y_, 1), (Y_, 2)]),
    '[[30,8]]': (5, 3, [(X_, 0), (Y_, 1), (Y_, 2)], [(X_, 1), (X_, 4), (Y_, 1)]),
}
def bb_code(name):
    return bb(*(BB_FAMILY.get(name) or BB_SMALL[name]))

def rotated_surface(d):
    """rotated surface code [[d^2, 1, d]]"""
    q = lambda i, j: i * d + j; HX, HZ = [], []
    for i in range(-1, d):
        for j in range(-1, d):
            qs = [q(a, b) for a in (i, i + 1) for b in (j, j + 1) if 0 <= a < d and 0 <= b < d]
            typ = 'X' if (i + j) % 2 == 0 else 'Z'
            if not ((0 <= i < d - 1) and (0 <= j < d - 1)):
                if len(qs) != 2: continue
                if typ == 'X' and not (i == -1 or i == d - 1): continue
                if typ == 'Z' and not (j == -1 or j == d - 1): continue
            row = np.zeros(d * d, int); row[qs] = 1; (HX if typ == 'X' else HZ).append(row)
    return css(np.array(HX), np.array(HZ))

def xzzx_surface(d):
    """XZZX surface code = rotated surface code with Hadamards on one checkerboard sublattice"""
    mask = np.array([(i + j) % 2 == 1 for i in range(d) for j in range(d)])
    return hadamard(rotated_surface(d), mask)

# ---------------- single-qubit Clifford deformations ----------------
CLIFFORD_MATS = [np.array(a, np.uint8) for a in ([[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 1], [0, 1]],
                                                  [[1, 0], [1, 1]], [[0, 1], [1, 1]], [[1, 1], [1, 0]])]
def local_clifford(tup, choice):
    """apply single-qubit Cliffords (mod Paulis), choice[i] in 0..5 indexes CLIFFORD_MATS acting on (x, z)"""
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup
    def f(a, b):
        a2, b2 = a.copy(), b.copy()
        for i, c in enumerate(choice):
            M = CLIFFORD_MATS[c]; a2[:, i] = (M[0, 0] * a[:, i] + M[1, 0] * b[:, i]) % 2; b2[:, i] = (M[0, 1] * a[:, i] + M[1, 1] * b[:, i]) % 2
        return a2, b2
    return f(sx, sz), f(lxx, lxz), f(lzx, lzz)

def hadamard(tup, mask):
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup; mask = np.asarray(mask, bool)
    def sw(a, b):
        a2, b2 = a.copy(), b.copy(); a2[:, mask], b2[:, mask] = b[:, mask], a[:, mask]; return a2, b2
    return sw(sx, sz), sw(lxx, lxz), sw(lzx, lzz)

def phase(tup, mask):
    """X -> Y on mask (z ^= x)"""
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup; mask = np.asarray(mask, bool)
    def f(a, b):
        b2 = b.copy(); b2[:, mask] ^= a[:, mask]; return a, b2
    return f(sx, sz), f(lxx, lxz), f(lzx, lzz)

def random_layer(tup, seed=1):
    """the random single-qubit Clifford layer used in the paper: H on a random half, then S on a random half"""
    m = params(tup)[0]; rng = np.random.default_rng(seed)
    return phase(hadamard(tup, rng.random(m) < 0.5), rng.random(m) < 0.5)

def optimise_layer(tup, lam, nsig=20, trials=30, sweeps=3, seed=0):
    """random search + greedy hill climbing over single-qubit Cliffords to maximise exact mu(lam) (requires r <= ~20).
    IMPORTANT: re-evaluate the result on fresh letters (training letters overfit)."""
    from .smallr import make
    m = params(tup)[0]; rng = np.random.default_rng(seed)
    def score(ch):
        c = make(local_clifford(tup, ch)); c.prepare(c.letters(nsig, 0)); return c.mu(lam)[0]
    best = max(((score(ch), ch) for ch in (rng.integers(0, 6, m) for _ in range(trials))), key=lambda t: t[0])
    s, ch = best[0], best[1].copy()
    for _ in range(sweeps):
        improved = False
        for i in range(m):
            for c in range(6):
                if c == ch[i]: continue
                ch2 = ch.copy(); ch2[i] = c; s2 = score(ch2)
                if s2 > s + 1e-9: s, ch, improved = s2, ch2, True
        if not improved: break
    return ch, s
