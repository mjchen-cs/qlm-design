import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Embedding on Wukong + stim noise simulation of the CSS-vs-XZZX learning-memory experiment; G estimation with
tensor-product readout mitigation."""
import sys, json; sys.path.insert(0, f'{REPO}/experiment'); sys.path.insert(0, f'{REPO}/learnmem_pkg')
import numpy as np, stim, networkx as nx
from build import prep_circuit, target_stabs
CHIP = f'{REPO}/design/origin_calib_data/chip.json'
def load_chip(f=CHIP):
    c = json.load(open(f)); SQ = {int(s['qubit']): s for s in c['single_qubits']}
    CZ = {tuple(sorted(d['qubits'])): d['fidelity'] for d in c['double_qubits'] if d['fidelity']}
    return SQ, CZ, set(int(q) for q in c['available_qubits'])
def best_embedding(edges, SQ, CZ, avail, cap=300000, top=5):
    H = nx.Graph()
    for (a, b), f in CZ.items():
        if a in avail and b in avail and f > 0.95: H.add_edge(a, b, f=f)
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(edges)
    gm = nx.algorithms.isomorphism.GraphMatcher(H, G); res = []
    for n, m in enumerate(gm.subgraph_monomorphisms_iter()):
        if n > cap: break
        inv = {v: k for k, v in m.items()}
        ro = [SQ[inv[i]]['readout_fidelity'] or 0.5 for i in range(10)]
        if min(ro) < 0.85: continue
        sc = sum(np.log(CZ[tuple(sorted((inv[a], inv[b])))]) for a, b in edges) + 0.5 * sum(np.log(ro))
        res.append((sc, [inv[i] for i in range(10)]))
    res.sort(reverse=True); return res[:top]
def cz_layers(edges):
    layers = []
    for e in edges:
        for L in layers:
            if all(set(e).isdisjoint(f) for f in L): L.append(e); break
        else: layers.append([e])
    return layers
def idle_channel(dt, T1, T2):
    lz = np.exp(-dt / T1); lx = np.exp(-dt / min(T2, 2 * T1))
    return ((1 - lz) / 4, (1 - lz) / 4, (1 + lz - 2 * lx) / 4)     # pX, pY, pZ of Pauli-twirled T1/T2
def chan_probs(lam):
    lx, ly, lz = lam; return ((1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4)
def experiment_circuit(kind, phys, lam_mem, SQ, CZ, noise=True, t_cz=0.1, t_1q=0.03):
    prep, edges, _ = prep_circuit(kind)
    local = stim.Circuit()
    for ins in prep:
        if ins.name not in ('RX', 'CZ'): local.append(ins)
    layers = cz_layers(edges); c = stim.Circuit(); c.append('RX', range(10))
    T1 = [SQ[q]['t1'] for q in phys]; T2 = [SQ[q]['t2'] for q in phys]
    f1 = [SQ[q]['gate_fidelity'] or 0.998 for q in phys]
    def idle(dt):
        if noise:
            for i in range(10): c.append('PAULI_CHANNEL_1', [i], idle_channel(dt, T1[i], T2[i]))
    def czlayer(L):
        for a, b in L:
            c.append('CZ', [a, b])
            if noise: c.append('DEPOLARIZE2', [a, b], min(0.75, 1.25 * (1 - CZ[tuple(sorted((phys[a], phys[b])))])))
        idle(t_cz)
    def onelayer(circ):
        c.__iadd__(circ)
        if noise:
            for i in range(10): c.append('DEPOLARIZE1', [i], 1.5 * (1 - f1[i]))
        idle(t_1q * 3)
    for L in layers: czlayer(L)
    onelayer(local)
    c.append('PAULI_CHANNEL_1', list(range(1, 10)), chan_probs(lam_mem))      # injected memory channel
    onelayer(local.inverse())
    for L in reversed(layers): czlayer(L)
    for i in range(10):
        if noise: c.append('Z_ERROR', [i], 1 - (SQ[phys[i]]['readout_fidelity'] or 0.9))
    c.append('MX', range(10))
    return c, prep
def decode_map(kind):
    """measured bit j = eigenvalue of g_j = U X_j U^dag; return F2 matrix mapping 10 bits -> (8 syndromes, xx, zz)"""
    prep, edges, _ = prep_circuit(kind); U = stim.Circuit()
    for ins in prep:
        if ins.name != 'RX': U.append(ins)
    T = stim.Tableau.from_circuit(U).inverse(); S, XX, ZZ = target_stabs(kind); M = []
    for t in S + [XX, ZZ]:
        p = T(t); xs, zs = p.to_numpy(); assert not zs.any(); M.append(xs.astype(np.uint8))
    return np.array(M)          # rows: target generators, cols: measured bits
def G_from_bits(bits, M, flips=None):
    """G for letters X, Y, Z from shots (n x 10), with optional tensor readout mitigation on the 2^10 distribution"""
    n = bits.shape[0]; idx = bits @ (1 << np.arange(10))
    P = np.bincount(idx, minlength=1024).astype(float) / n
    if flips is not None:
        P = P.reshape([2] * 10)
        for q in range(10):
            f = flips[q]; Rinv = np.linalg.inv(np.array([[1 - f, f], [f, 1 - f]]))
            P = np.moveaxis(np.tensordot(Rinv, np.moveaxis(P, 9 - q, 0), axes=1), 0, 9 - q)
        P = P.reshape(-1)
    allb = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(np.uint8)
    T = (allb @ M.T) % 2                         # per outcome: 8 syndrome bits, xx, zz
    syn = T[:, :8] @ (1 << np.arange(8)); xx, zz = T[:, 8], T[:, 9]
    out = []
    for b in (xx, (xx + zz) % 2, zz):            # letters X, Y, Z
        sgn = 1 - 2 * b.astype(float); q = np.bincount(syn, weights=P, minlength=256); A = np.bincount(syn, weights=P * sgn, minlength=256)
        ok = q > 1e-12; out.append(float(np.sum(A[ok] ** 2 / q[ok])))
    return np.array(out)
def predict(kind, phys, lam, SQ, CZ, shots=200000, noise=True, mitigate=True, seed=0):
    c, _ = experiment_circuit(kind, phys, lam, SQ, CZ, noise=noise)
    bits = c.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    flips = [1 - (SQ[q]['readout_fidelity'] or 0.9) for q in phys] if (noise and mitigate) else None
    G = G_from_bits(bits, decode_map(kind), flips)
    G = np.clip(G, 1e-6, None); mu = float(np.exp(np.log(G).sum() / 4))    # k = 1: mu = (G_X G_Y G_Z)^(1/4)
    return G, mu
if __name__ == '__main__':
    SQ, CZ, avail = load_chip()
    _, edges, _ = prep_circuit('css')
    emb = best_embedding(edges, SQ, CZ, avail); print('best embeddings:', emb[:3])
    phys = emb[0][1]
    for t in (0.45, 0.55):
        lam = (t, t, 0.95)
        for kind in ('css', 'xzzx'):
            G0, mu0 = predict(kind, phys, lam, SQ, CZ, noise=False, shots=100000)
            G1, mu1 = predict(kind, phys, lam, SQ, CZ, noise=True)
            G2, mu2 = predict(kind, phys, lam, SQ, CZ, noise=True, mitigate=False)
            print(f't={t} {kind:5s} ideal mu {mu0:.3f} G {np.round(G0,3)} | hw+mitig mu {mu1:.3f} G {np.round(G1,3)} | hw raw mu {mu2:.3f}')
        bell = np.sqrt(t * t * 0.95); print(f't={t} Bell ideal mu {bell:.3f}')
