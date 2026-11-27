import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Statistical power vs (circuits, shots/circuit) for the code experiment: each circuit has ONE injected error pattern (shots share it)."""
import sys; sys.path.insert(0, f'{REPO}/experiment'); sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, stim
from expt_circuits import site_circuits
from make_site import to_stim
from est_test import tables, pp
S = site_circuits(); rng = np.random.default_rng(0)
def sample_circuits(d, C, shots, ro=0.04):
    # per circuit: deterministic ideal outcome for its error pattern; readout flips per shot
    c = stim.Circuit(); c.append('R', range(10)); c += to_stim(d['enc']); c.append('PAULI_CHANNEL_1', d['memory'], pp((0.5, 0.5, 0.95)))
    c += to_stim(d['dec']); c.append('M', range(10))
    base = c.compile_sampler(seed=int(rng.integers(1e9))).sample(C).astype(np.int64)        # one pattern per circuit
    out = np.repeat(base, shots, 0) ^ (rng.random((C * shots, 10)) < ro)
    return (out @ (1 << (9 - np.arange(10)))).reshape(C, shots)
def G_circuit_level(idx, syn, b, nb):
    C, sh = idx.shape; s = syn[idx]; sg = 1 - 2 * b[idx]
    v = np.zeros((C, nb)); u = np.zeros((C, nb))
    for c in range(C):
        np.add.at(v[c], s[c], sg[c] / sh); np.add.at(u[c], s[c], 1.0 / sh)
    q = u.mean(0); Sv = v.sum(0); A2 = (Sv ** 2 - (v ** 2).sum(0)) / (C * (C - 1)); ok = q > 0
    return float(np.sum(A2[ok] / q[ok]))
for kind in ('css9', 'xzzx9'):
    d = S[kind]; syn, B, nb = tables(d)
    for C, sh in ((4000, 40), (16000, 10), (32000, 5)):
        vals = {l: [] for l in 'XYZ'}
        for rep in range(20):
            idx = sample_circuits(d, C // 3, sh, ro=0.0)
            for l in 'XYZ': vals[l].append(G_circuit_level(idx, syn, B[l], nb))
        print(kind, f'C={C} shots={sh}', {l: '%.4f+-%.4f' % (np.mean(v), np.std(v)) for l, v in vals.items()}, flush=True)
