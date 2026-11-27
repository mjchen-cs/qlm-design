import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
"""Exact circuit-level evaluator for the Wukong learning-memory experiment (same noise model as fit/fitmodel.py).
Every Pauli noise location is propagated (backwards Heisenberg picture of the 10 final Z measurements) to its outcome-flip
pattern; the outcome distribution is the XOR-convolution of all channels, computed exactly with a Walsh-Hadamard transform.
Then measured asymmetric readout (exact tensor) and G per letter. No sampling, ~10 ms per (code, channel)."""
import json, sys, numpy as np
sys.path.insert(0, f'{REPO}/experiment/fit')
from fitmodel import SITE, PHYS, T1, T2, F1, CZF, RO_MEAS, RO_CAL, lam_of, chan, moments, apply_readout, G_exact
n = 10
POP = np.array([bin(i).count('1') & 1 for i in range(1024)], dtype=np.int8)
CHI = (1 - 2 * POP[np.bitwise_and.outer(np.arange(1024), np.arange(1024))]).astype(np.float64)   # chi[s, m]
W = 1 << (9 - np.arange(n))                                                                      # position j -> bit weight
def events(ops_enc, ops_dec, mem, sysq, lam, twirl, s_cz, s_phi, s_1q=1.0, dt=0.04, layer=None):
    """Forward list: ('g', name, qubits) | ('c1', q, (pX,pY,pZ)) | ('c2', (a,b), p).  layer: dict pos -> list of 1q gate names
    (applied after the encoder; inverse before the decoder), merged into the adjacent 1q slot (native_1q merges them)."""
    T2e = 1 / (1 / (2 * T1) + s_phi * np.clip(1 / T2 - 1 / (2 * T1), 0, None))
    lz = np.exp(-dt / T1); lx = np.exp(-dt / T2e); idle = np.stack([(1 - lz) / 4, (1 - lz) / 4, (1 + lz - 2 * lx) / 4], 1)
    ev = []
    def run(ops):
        for Mo in moments(ops):
            touched = set()
            for nm, q, p in Mo:
                ev.append(('g', nm, q, p))
                if nm == 'CZ': ev.append(('c2', q, min(0.75, s_cz * 1.25 * (1 - CZF[tuple(sorted((PHYS[q[0]], PHYS[q[1]])))]))))
                else: touched.add(q[0])
            for a in touched: ev.append(('c1', a, tuple(np.array([1, 1, 1]) * s_1q * 1.5 * (1 - F1[a]) / 3)))
            for a in range(n): ev.append(('c1', a, tuple(idle[a])))
    enc = [tuple((g[0], tuple(g[1]), tuple(g[2]))) for g in ops_enc]; dec = [tuple((g[0], tuple(g[1]), tuple(g[2]))) for g in ops_dec]
    if layer:   # append the layer to the encoder and its inverse to the decoder (single-qubit gates -> merged slots)
        enc = enc + [(g, (a,), ()) for a, gs in layer.items() for g in gs]
        inv = {'H': 'H', 'S': 'SDG', 'SDG': 'S', 'RXP': 'RXM', 'RXM': 'RXP'}
        dec = [(inv[g], (a,), ()) for a, gs in layer.items() for g in reversed(gs)] + dec
    run(enc)
    pp = chan(lam)
    for a in mem: ev.append(('c1', a, tuple(pp)))
    if twirl is not None: ev.append(('c1', sysq, {'X': (0.5, 0, 0), 'Y': (0, 0.5, 0), 'Z': (0, 0, 0.5)}[twirl]))
    for a in range(n): ev.append(('c1', a, tuple(idle[a])))
    run(dec)
    return ev
def flip_dist(ev):
    """Exact distribution of the outcome flip pattern (noiseless outcome = all zeros)."""
    X = np.zeros((n, n), bool); Z = np.eye(n, dtype=bool)          # back-propagated observables Z_j: rows j, cols qubits
    F = np.ones(1024)
    for e in reversed(ev):
        if e[0] == 'g':
            nm, q = e[1], e[2]
            if nm == 'CZ':
                a, b = q; Z[:, b] ^= X[:, a]; Z[:, a] ^= X[:, b]
            elif nm == 'H': a = q[0]; X[:, a], Z[:, a] = Z[:, a].copy(), X[:, a].copy()
            elif nm in ('S', 'SDG'): a = q[0]; Z[:, a] ^= X[:, a]
            elif nm in ('RX', 'RXP', 'RXM'):
                a = q[0]
                if nm == 'RX' and abs(abs(e[3][0]) - np.pi) < 1e-9: continue   # RX(pi) = Pauli
                X[:, a] ^= Z[:, a]
            elif nm in ('X', 'RZ', 'Y', 'Z'): pass                                  # Paulis (RZ(pi)) only flip signs
            else: raise ValueError(nm)
        elif e[0] == 'c1':
            a = e[1]; px, py, pz = e[2]
            if px + py + pz == 0: continue
            mx = int(Z[:, a] @ W); mz = int(X[:, a] @ W); my = mx ^ mz
            F *= (1 - px - py - pz) + px * CHI[:, mx] + py * CHI[:, my] + pz * CHI[:, mz]
        else:
            (a, b), p = e[1], e[2]
            ma = [0, int(Z[:, a] @ W), int((Z[:, a] ^ X[:, a]) @ W), int(X[:, a] @ W)]
            mb = [0, int(Z[:, b] @ W), int((Z[:, b] ^ X[:, b]) @ W), int(X[:, b] @ W)]
            f = (1 - p) * np.ones(1024)
            for i in range(4):
                for j in range(4):
                    if i or j: f += p / 15 * CHI[:, ma[i] ^ mb[j]]
            F *= f
    return np.clip(CHI @ F / 1024, 0, None)
def G_code(kind, code, s_cz=0.84, s_phi=2.14, ro=RO_MEAS, layer=None, base=None, noise=True):
    d = SITE[base or kind]; lam = lam_of(code); out = []
    for i, l in enumerate('XYZ'):
        if noise: ev = events(d['enc'], d['dec'], d['memory'], d['system'], lam, l, s_cz, s_phi, layer=layer)
        else: ev = events(d['enc'], d['dec'], d['memory'], d['system'], lam, l, 0, 0, s_1q=0, dt=1e-12, layer=layer)
        P = apply_readout(flip_dist(ev), ro); out.append(G_exact(P, base or kind)[i])
    return np.array(out)
