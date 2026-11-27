import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Exact circuit-level evaluation of a coded learning memory.
Register: k data qubits (logical inputs, positions 0..k-1) + r ancillas in |0> (positions k..m-1).
Circuit: encoder U (d layers of random 2-qubit Cliffords on random pairs) -> idle memory noise -> decoder U^dag
-> ancillas measured in Z (syndrome = X-part of the final Pauli frame on the ancillas), data = logical frame.
Noise: after every 2-qubit gate a 2-qubit depolarizing channel with total probability p = 5e/4 (average infidelity e);
idle: single-qubit Pauli channel with eigenvalues lam on every qubit between encoder and decoder.
Every fault is propagated (Clifford conjugation) to a vector v in F2^(r + 2k) (syndrome bits, logical x bits, logical z bits);
independent mechanisms combine through characteristic functions, and one WHT gives P(s, L) exactly.
Phenomenological model for comparison: same code, i.i.d. memory noise lam_eff = lam * (1 - 4e/3)^(n_gates per qubit)."""
import sys, numpy as np, stim
sys.path.insert(0, f'{REPO}/theory')
from exact_codes import wht_axis0, metrics

def random_circuit(m, d, rng):
    layers = []
    for t in range(d):
        perm = rng.permutation(m)
        layers.append([((int(perm[i]), int(perm[i + 1])), stim.Tableau.random(2)) for i in range(0, m - 1, 2)])
    return layers

def tableau_of(layers, m, inverse=False):
    T = stim.Tableau(m)
    seq = layers if not inverse else [[(q, g.inverse()) for q, g in reversed(L)] for L in reversed(layers)]
    for L in seq:
        for q, g in L: T.append(g, list(q))
    return T

class CircuitMemory:
    def __init__(self, m, k, d, seed=0):
        rng = np.random.default_rng(seed)
        self.m, self.k, self.d, self.r = m, k, d, m - k
        self.enc = random_circuit(m, d, rng)
        self.U = tableau_of(self.enc, m); self.Ud = tableau_of(self.enc, m, inverse=True)
        self.dec = [[(q, g.inverse()) for q, g in reversed(L)] for L in reversed(self.enc)]
        # suffix tableaus: after encoder layer t (t = 0..d-1) the rest is enc[t+1:] + dec;  after decoder layer t: dec[t+1:]
        self.suffix_enc, self.suffix_dec = [], []
        for t in range(d):
            T = stim.Tableau(m)
            for L in self.enc[t + 1:] + self.dec:
                for q, g in L: T.append(g, list(q))
            self.suffix_enc.append(T)
        for t in range(d):
            T = stim.Tableau(m)
            for L in self.dec[t + 1:]:
                for q, g in L: T.append(g, list(q))
            self.suffix_dec.append(T)
        self.N = self.r + 2 * self.k

    def vec(self, P):
        """final frame P (stim.PauliString on m qubits) -> integer bit vector (syndrome r | logical x k | logical z k)"""
        v = 0
        for j in range(self.r):                       # ancilla k+j: syndrome = X component
            if P[self.k + j] in (1, 2): v |= 1 << j
        for a in range(self.k):
            if P[a] in (1, 2): v |= 1 << (self.r + a)
            if P[a] in (2, 3): v |= 1 << (self.r + self.k + a)
        return v

    def basis_images(self, T, qubits):
        """images under T of X,Z on each listed qubit, as bit vectors"""
        out = []
        for q in qubits:
            for name in ("X", "Z"):
                P = stim.PauliString(self.m); P[q] = name; out.append(self.vec(T(P)))
        return out

    def mechanisms(self, e, lam, gate_noise=True, idle=True, lam_override=None):
        mech = []   # list of (list of (v, prob))
        if gate_noise and e > 0:
            p = 5 * e / 4
            for t in range(self.d):
                for (Tsuf, L) in ((self.suffix_enc[t], self.enc[t]), (self.suffix_dec[t], self.dec[t])):
                    for (q, g) in L:
                        bx1, bz1, bx2, bz2 = self.basis_images(Tsuf, q)
                        outs = []
                        for a in range(4):
                            for b in range(4):
                                if a == 0 and b == 0: continue
                                v = (bx1 if a in (1, 2) else 0) ^ (bz1 if a in (2, 3) else 0) ^ (bx2 if b in (1, 2) else 0) ^ (bz2 if b in (2, 3) else 0)
                                outs.append((v, p / 15))
                        mech.append(outs)
        if idle:
            lX, lY, lZ = lam_override if lam_override is not None else lam
            pX, pY, pZ = (1 + lX - lY - lZ) / 4, (1 - lX + lY - lZ) / 4, (1 - lX - lY + lZ) / 4
            for q in range(self.m):
                bx, bz = self.basis_images(self.Ud, [q])
                mech.append([(bx, pX), (bx ^ bz, pY), (bz, pZ)])
        return mech

    def joint(self, mech):
        N = self.N; u = np.arange(2 ** N, dtype=np.uint32); chi = np.ones(2 ** N)
        for outs in mech:
            ptot = sum(pp for _, pp in outs); f = np.full(2 ** N, 1.0 - ptot)
            for v, pp in outs:
                f += pp * (1.0 - 2.0 * (np.bitwise_count(u & np.uint32(v)) & 1).astype(np.float64))
            chi *= f
        P = wht_axis0(chi) / 2 ** N; P[P < 0] = 0
        return P.reshape(4 ** self.k, 2 ** self.r)

    def mu_circuit(self, e, lam):
        return metrics(self.joint(self.mechanisms(e, lam)), self.k)

    def mu_pheno(self, e, lam, per_qubit_gates=None):
        n = 2 * self.d if per_qubit_gates is None else per_qubit_gates
        f = (1 - 4 * e / 3) ** n
        return metrics(self.joint(self.mechanisms(0, None, gate_noise=False, lam_override=tuple(np.array(lam) * f))), self.k)
