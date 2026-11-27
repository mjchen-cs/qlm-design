# -*- coding: utf-8 -*-
import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Exact P(s, L) for an [[m,k]] stabilizer code under i.i.d. Pauli noise lam=(lX,lY,lZ), and from it
   P_fail (coset-MLD block failure), K = 2^k sum_{s,L} P(s,L)^2/q_s, mu_soft (per logical qubit, uniform letters).
Method: v(E) = (symp(E,g_i))_i over generators g = [stabilizers (r), logical X (k), logical Z (k)] is linear in E,
so its characteristic function at u is lambda_{prod g_i^{u_i}} = prod_qubits lam[...]; one WHT of length 2^(m+k)
gives P(v) exactly.  Cost O((m+k) 2^(m+k))."""
import numpy as np, stim

def wht_axis0(a):
    """unnormalized Walsh-Hadamard transform along axis 0 (length power of 2), in place on a copy"""
    a = np.array(a, dtype=np.float64, copy=True); n = a.shape[0]; rest = a.shape[1:]; h = 1
    while h < n:
        v = a.reshape((-1, 2, h) + rest); x = v[:, 0].copy(); v[:, 0] += v[:, 1]; v[:, 1] = x - v[:, 1]; h *= 2
    return a

def code_from_tableau(T, k):
    m = len(T)
    stabs = [T.z_output(j) for j in range(k, m)]
    return stabs, [T.x_output(j) for j in range(k)], [T.z_output(j) for j in range(k)]

def code_from_stabilizers(strs):
    S = [stim.PauliString(s) for s in strs]
    T = stim.Tableau.from_stabilizers(S, allow_underconstrained=True, allow_redundant=True)
    m = len(T); r = len(S)  # assumes independent generators
    return S, [T.x_output(j) for j in range(r, m)], [T.z_output(j) for j in range(r, m)]

def joint_table(stabs, lx, lz, lam):
    gens = list(stabs) + list(lx) + list(lz); r, k = len(stabs), len(lx); N = r + 2 * k
    m = len(gens[0]); lX, lY, lZ = lam
    lut = np.array([1.0, lX, lZ, lY])            # index x + 2z
    u = np.arange(2 ** N, dtype=np.uint32); f = np.ones(2 ** N)
    for i in range(m):
        a = b = 0
        for j, g in enumerate(gens):
            p = g[i]                                  # 0 I, 1 X, 2 Y, 3 Z
            if p in (1, 2): a |= 1 << j
            if p in (2, 3): b |= 1 << j
        x = np.bitwise_count(u & np.uint32(a)) & 1; z = np.bitwise_count(u & np.uint32(b)) & 1
        f *= lut[x + 2 * z]
    P = wht_axis0(f) / 2 ** N
    P[P < 0] = 0.0
    return P.reshape(4 ** k, 2 ** r)                  # [L, s]

def metrics(P, k):
    q = P.sum(0); ok = q > 1e-300; P = P[:, ok]; q = q[ok]
    Pf = 1.0 - P.max(0).sum()
    Kn = float(((P ** 2).sum(0) / q).sum())          # K / 2^k = arithmetic mean of G
    A = wht_axis0(P)                                   # A[sigma, s] = sum_L chi_sigma(L) P(L,s)
    G = (A ** 2 / q).sum(1)
    G = np.maximum(G, 1e-300)
    mu = float(np.exp(np.mean(np.log(G)) / k))
    return dict(Pf=float(Pf), log2K=float(np.log2(Kn) + k), mu=mu, Kn=Kn)

def depol(eta): return (eta, eta, eta)

def bisect(fun, target, lo=0.40, hi=0.999, it=16):
    """smallest eta with fun(eta) >= target (fun increasing in eta)"""
    if fun(hi) < target: return np.nan
    for _ in range(it):
        mid = (lo + hi) / 2
        if fun(mid) < target: lo = mid
        else: hi = mid
    return (lo + hi) / 2
