# -*- coding: utf-8 -*-
import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Exact per-letter factors G_sigma for stabilizer codes with few stabilizers (r <= ~22) and ANY block length m.
  q_s = 2^-r sum_{g in S} (-1)^{s.g} lam(g),   A_s(sigma) = 2^-r sum_{g in S} (-1)^{s.g} lam(g sigma)
  G_sigma = sum_s A_s(sigma)^2 / q_s,   mu_soft = exp(E_sigma log G_sigma / k)  (sigma uniform over 4^k letters)
The stabilizer group is enumerated once, bit-packed into uint64 words; lam(P) = lX^nX lY^nY lZ^nZ by popcounts.
Cost per letter: O(2^r (m/64 + r)).  Letters are sampled (nsig) when 4^k is large; the same letters are used at
every noise level so that thresholds are found by bisection on a deterministic function."""
import numpy as np

def pack(v):
    """bool/uint8 vector(s) of length m -> uint64 words"""
    v = np.atleast_2d(np.asarray(v, np.uint8)); m = v.shape[1]; W = (m + 63) // 64
    pad = np.zeros((v.shape[0], 64 * W), np.uint8); pad[:, :m] = v
    w = np.packbits(pad.reshape(v.shape[0], W, 64)[:, :, ::-1], axis=2, bitorder="big")
    return w.view(">u8").astype(np.uint64).reshape(v.shape[0], W)

class Code:
    def __init__(self, sx, sz, lxx, lxz, lzx, lzz):
        """stabilizers (sx|sz): r x m; logical X_a = (lxx|lxz)[a], logical Z_a = (lzx|lzz)[a]"""
        self.m = sx.shape[1]; self.r = sx.shape[0]; self.k = lxx.shape[0]
        Sx, Sz = pack(sx), pack(sz); r = self.r; W = Sx.shape[1]
        Gx = np.zeros((2 ** r, W), np.uint64); Gz = np.zeros((2 ** r, W), np.uint64)
        for j in range(r):
            Gx[2 ** j:2 ** (j + 1)] = Gx[:2 ** j] ^ Sx[j]; Gz[2 ** j:2 ** (j + 1)] = Gz[:2 ** j] ^ Sz[j]
        self.Gx, self.Gz = Gx, Gz
        self.LXx, self.LXz, self.LZx, self.LZz = pack(lxx), pack(lxz), pack(lzx), pack(lzz)

    def all_letters(self):
        import itertools
        z0 = np.zeros((1, self.LXx.shape[1]), np.uint64); out = []
        for bits in itertools.product([0, 1], repeat=2 * self.k):
            b = np.array(bits[:self.k], bool); c = np.array(bits[self.k:], bool)
            out.append((np.bitwise_xor.reduce(np.vstack([self.LXx[b], self.LZx[c], z0]), 0),
                        np.bitwise_xor.reduce(np.vstack([self.LXz[b], self.LZz[c], z0]), 0)))
        return out

    def letters(self, nsig, seed=0):
        if 4 ** self.k <= nsig: return self.all_letters()
        rng = np.random.default_rng(seed); out = []
        for _ in range(nsig):
            b = rng.integers(0, 2, self.k).astype(bool); c = rng.integers(0, 2, self.k).astype(bool)
            x = np.bitwise_xor.reduce(np.vstack([self.LXx[b], self.LZx[c], np.zeros((1, self.LXx.shape[1]), np.uint64)]), 0)
            z = np.bitwise_xor.reduce(np.vstack([self.LXz[b], self.LZz[c], np.zeros((1, self.LXx.shape[1]), np.uint64)]), 0)
            out.append((x, z))
        return out

    def counts(self, sx=None, sz=None):
        x = self.Gx if sx is None else self.Gx ^ sx; z = self.Gz if sz is None else self.Gz ^ sz
        nY = np.bitwise_count(x & z).sum(1); nX = np.bitwise_count(x).sum(1) - nY; nZ = np.bitwise_count(z).sum(1) - nY
        return nX.astype(np.int32), nY.astype(np.int32), nZ.astype(np.int32)

    def prepare(self, sig, depol_only=False):
        """precompute Pauli-type counts for the identity and each letter (independent of lam);
        depol_only: store only the total weight (uint8), enough for lam = (eta, eta, eta)"""
        self.depol_only = depol_only
        if depol_only:
            w = lambda c: (c[0] + c[1] + c[2]).astype(np.uint8)
            self._c0 = w(self.counts()); self._cs = [w(self.counts(*s)) for s in sig]
        else:
            u8 = lambda c: np.stack(c).astype(np.uint8)
            self._c0 = u8(self.counts()); self._cs = [u8(self.counts(*s)) for s in sig]

    def logG(self, lam):
        """works for any real eigenvalues (signs handled explicitly; zero eigenvalues allowed)"""
        lam = np.asarray(lam, float)
        if self.depol_only:
            assert np.all(lam == lam[0]), "depol_only codes need lam = (eta, eta, eta)"
            tab = lam[0] ** np.arange(256); f = lambda c: tab[c]
        else:
            tabs = [lam[i] ** np.arange(256) for i in range(3)]     # exact powers, sign included
            f = lambda c: tabs[0][c[0]] * tabs[1][c[1]] * tabs[2][c[2]]
        q = wht(f(self._c0)) / 2 ** self.r; ok = q > 1e-300; q = q[ok]
        return np.array([np.log(max(np.sum((wht(f(c)) / 2 ** self.r)[ok] ** 2 / q), 1e-300)) for c in self._cs])

    def mu(self, lam):
        lg = self.logG(lam); return float(np.exp(lg.mean() / self.k)), float(np.exp(lg.mean() / self.k) * lg.std() / np.sqrt(len(lg)) / self.k)

def wht(a):
    a = np.array(a, np.float64, copy=True); h = 1; N = len(a)
    while h < N:
        v = a.reshape(-1, 2, h); x = v[:, 0].copy(); v[:, 0] += v[:, 1]; v[:, 1] = x - v[:, 1]; h *= 2
    return a

def threshold(code, lam_of_eta, lo=0.5, hi=0.75, it=14):
    f = lambda e: code.mu(lam_of_eta(e))[0]
    if f(hi) < 0.5: return np.nan
    if f(lo) > 0.5: return lo
    for _ in range(it):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0.5 else (lo, mid)
    return (lo + hi) / 2

# ---------------- code constructions (binary symplectic, numpy) ----------------
def from_stim_tableau(T, k):
    """stabilizers = Z-images of qubits k..m-1, logicals = X/Z images of qubits 0..k-1"""
    m = len(T)
    def xz(p):
        a = np.array([p[i] for i in range(m)]); return ((a == 1) | (a == 2)).astype(np.uint8), ((a == 2) | (a == 3)).astype(np.uint8)
    S = [xz(T.z_output(j)) for j in range(k, m)]; LX = [xz(T.x_output(j)) for j in range(k)]; LZ = [xz(T.z_output(j)) for j in range(k)]
    st = lambda L: (np.array([a for a, b in L]).reshape(len(L), m), np.array([b for a, b in L]).reshape(len(L), m))
    return st(S), st(LX), st(LZ)

def from_strings(stabs):
    import stim
    S = [stim.PauliString(s) for s in stabs]
    T = stim.Tableau.from_stabilizers(S, allow_underconstrained=True)
    m = len(T); r = len(S)
    # reorder so that stabilizers are images of the LAST r qubits is not needed: build directly
    def xz(p):
        a = np.array([p[i] for i in range(m)]); return ((a == 1) | (a == 2)).astype(np.uint8), ((a == 2) | (a == 3)).astype(np.uint8)
    S2 = [xz(s) for s in S]; LX = [xz(T.x_output(j)) for j in range(r, m)]; LZ = [xz(T.z_output(j)) for j in range(r, m)]
    st = lambda L: (np.array([a for a, b in L]).reshape(len(L), m), np.array([b for a, b in L]).reshape(len(L), m))
    return st(S2), st(LX), st(LZ)

def concatenate(inner, outer):
    """inner [[n1,k1]], outer [[n2,k2]] -> [[n1 n2, k1 k2]]: n2 inner blocks; outer block a (a < k1) acts on logical a
    of every inner block (interleaved).  Each argument: ((sx,sz),(lxx,lxz),(lzx,lzz))."""
    (isx, isz), (ilxx, ilxz), (ilzx, ilzz) = inner; (osx, osz), (olxx, olxz), (olzx, olzz) = outer
    n1, k1, n2, k2 = isx.shape[1], ilxx.shape[0], osx.shape[1], olxx.shape[0]; m = n1 * n2
    def lift(px, pz, a):
        """outer Pauli (px,pz) on n2 positions, placed on inner logical a of each block"""
        X = np.zeros(m, np.uint8); Z = np.zeros(m, np.uint8)
        for j in range(n2):
            sl = slice(j * n1, (j + 1) * n1)
            if px[j]: X[sl] ^= ilxx[a]; Z[sl] ^= ilxz[a]
            if pz[j]: X[sl] ^= ilzx[a]; Z[sl] ^= ilzz[a]
        return X, Z
    SX, SZ, LXX, LXZ, LZX, LZZ = [], [], [], [], [], []
    for j in range(n2):
        for t in range(isx.shape[0]):
            X = np.zeros(m, np.uint8); Z = np.zeros(m, np.uint8); X[j * n1:(j + 1) * n1] = isx[t]; Z[j * n1:(j + 1) * n1] = isz[t]
            SX.append(X); SZ.append(Z)
    for a in range(k1):
        for t in range(osx.shape[0]):
            X, Z = lift(osx[t], osz[t], a); SX.append(X); SZ.append(Z)
        for b in range(k2):
            X, Z = lift(olxx[b], olxz[b], a); LXX.append(X); LXZ.append(Z)
            X, Z = lift(olzx[b], olzz[b], a); LZX.append(X); LZZ.append(Z)
    A = lambda L: np.array(L, np.uint8)
    return (A(SX), A(SZ)), (A(LXX), A(LXZ)), (A(LZX), A(LZZ))

def check(code_tuple):
    """verify commutation relations"""
    (sx, sz), (lxx, lxz), (lzx, lzz) = code_tuple
    sp = lambda ax, az, bx, bz: (ax @ bz.T + az @ bx.T) % 2
    assert not sp(sx, sz, sx, sz).any(), "stabilizers do not commute"
    assert not sp(sx, sz, lxx, lxz).any() and not sp(sx, sz, lzx, lzz).any(), "logical/stabilizer"
    k = lxx.shape[0]
    assert (sp(lxx, lxz, lzx, lzz) == np.eye(k)).all() and not sp(lxx, lxz, lxx, lxz).any() and not sp(lzx, lzz, lzx, lzz).any(), "logical algebra"

def make(code_tuple):
    check(code_tuple); (sx, sz), (lxx, lxz), (lzx, lzz) = code_tuple
    return Code(sx, sz, lxx, lxz, lzx, lzz)

depol = lambda e: (e, e, e)
