import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Hardware-noise prediction for the routed CSS / XZZX experiment on Wukong."""
import sys, json; sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, stim
from sim import load_chip, idle_channel, chan_probs, decode_map, G_from_bits
from build import prep_circuit
R = json.load(open(f'{REPO}/experiment/route_best.json'))
def layers_of(ops):
    L = []; last = {}
    for g, p, q in ops:
        k = max(last.get(p, -1), last.get(q, -1)) + 1
        while len(L) <= k: L.append([])
        L[k].append((g, p, q)); last[p] = last[q] = k + (2 if g == 'SWAP' else 0)
        if g == 'SWAP':
            while len(L) <= k + 2: L.append([])
    return L
def build_circuit(kind, lam, SQ, CZ, noise=True, t2q=0.1, t1q=0.03, scale=1.0):
    place0 = {int(k): v for k, v in R['place'].items()}; ops = [tuple(o) for o in R['ops']]
    phys = sorted(set(place0.values())); idx = {p: i for i, p in enumerate(phys)}; n = len(phys)
    prep, _, _ = prep_circuit(kind); local = stim.Circuit()
    for ins in prep:
        if ins.name not in ('RX', 'CZ'): local.append(ins)
    place = dict(place0)                                  # track final placement
    for g, p, q in ops:
        if g == 'SWAP':
            inv = {v: k for k, v in place.items()}; a, b = inv.get(p), inv.get(q)
            if a is not None: place[a] = q
            if b is not None: place[b] = p
    c = stim.Circuit(); c.append('RX', range(n))
    T1 = [SQ[p]['t1'] for p in phys]; T2 = [SQ[p]['t2'] for p in phys]; F1 = [SQ[p]['gate_fidelity'] or 0.998 for p in phys]
    def idle(dt):
        if noise:
            for i in range(n): c.append('PAULI_CHANNEL_1', [i], idle_channel(dt, T1[i], T2[i]))
    def two(g, p, q):
        i, j = idx[p], idx[q]; pe = min(0.75, scale * 1.25 * (1 - CZ[tuple(sorted((p, q)))]))
        reps = 3 if g == 'SWAP' else 1
        if g == 'SWAP': c.append('SWAP', [i, j])
        else: c.append('CZ', [i, j])
        if noise:
            for _ in range(reps): c.append('DEPOLARIZE2', [i, j], pe)
    def run_ops(seq):
        for L in layers_of(seq):
            for g, p, q in L: two(g, p, q)
            idle(t2q * (3 if any(g == 'SWAP' for g, _, _ in L) else 1))
    def local_layer(circ, pl):
        m = {k: idx[v] for k, v in pl.items()}
        for ins in circ:
            c.append(ins.name, [m[t.value] for t in ins.targets_copy()])
        if noise:
            for i in range(n): c.append('DEPOLARIZE1', [i], scale * 1.5 * (1 - F1[i]))
        idle(3 * t1q)
    run_ops(ops); local_layer(local, place)
    c.append('PAULI_CHANNEL_1', [idx[place[j]] for j in range(1, 10)], chan_probs(lam))
    local_layer(local.inverse(), place)
    inv_ops = list(reversed(ops)); run_ops(inv_ops)
    for j in range(10):
        if noise: c.append('Z_ERROR', [idx[place0[j]]], 1 - (SQ[place0[j]]['readout_fidelity'] or 0.9))
    c.append('MX', [idx[place0[j]] for j in range(10)])
    return c, [place0[j] for j in range(10)]
def predict(kind, lam, SQ, CZ, shots=160000, noise=True, mitigate=True, seed=0, scale=1.0):
    c, physj = build_circuit(kind, lam, SQ, CZ, noise, scale=scale)
    bits = c.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    flips = [1 - (SQ[p]['readout_fidelity'] or 0.9) for p in physj] if (noise and mitigate) else None
    G = np.clip(G_from_bits(bits, decode_map(kind), flips), 1e-6, None)
    return G, float(np.exp(np.log(G).sum() / 4))
if __name__ == '__main__':
    SQ, CZ, avail = load_chip()
    for t in (0.40, 0.50, 0.60):
        lam = (t, t, 0.95)
        for kind in ('css', 'xzzx'):
            G0, m0 = predict(kind, lam, SQ, CZ, noise=False, shots=100000)
            Gs = [predict(kind, lam, SQ, CZ, seed=s) for s in range(4)]
            Gm = np.mean([g for g, _ in Gs], 0); Gsd = np.std([g for g, _ in Gs], 0); ms = [m for _, m in Gs]
            print(f't={t:.2f} {kind:4s} ideal mu {m0:.3f} G {np.round(G0,3)} | hardware mu {np.mean(ms):.3f}+-{np.std(ms):.3f} G {np.round(Gm,3)} +- {np.round(Gsd,3)}', flush=True)
        print(f't={t:.2f} Bell ideal mu {np.sqrt(t*t*0.95):.3f}')
