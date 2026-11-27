import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
"""Circuit-level noise model of the Wukong CSS/XZZX experiment, simulated on the exact gate lists that ran (site.json).
Moments of 40 ns (CZ and merged single-qubit gates); noise: CZ depolarizing s_cz*1.25*(1-F_cz), 1q depolarizing 1.5*(1-F_1q),
idle Pauli-twirled T1/T2 per moment with dephasing rate scaled by s_phi, injected memory channel, measured asymmetric readout.
Exact G per letter from the simulated outcome distribution (no circuit-sampling bias)."""
import json, sys, numpy as np, stim
EXP = f'{REPO}/experiment'
sys.path.insert(0, EXP); sys.path.insert(0, f'{REPO}/experiment')
from expt_analyze import _tables
PI = float(np.pi)
def to_stim(ops):
    c = stim.Circuit(); m = {'H': 'H', 'S': 'S', 'SDG': 'S_DAG', 'X': 'X', 'CZ': 'CZ'}
    for n, q, p in ops:
        if n in m: c.append(m[n], list(q))
        elif n == 'RZ' and abs(abs(p[0]) - PI) < 1e-9: c.append('Z', list(q))
        elif n == 'RX': c.append('SQRT_X' if p[0] > 0 else 'SQRT_X_DAG', list(q))
        elif n == 'BARRIER': pass
        else: raise ValueError((n, p))
    return c
SITE = json.load(open(f'{EXP}/site.json')); PHYS = SITE['phys']
chip = json.load(open(f'{EXP}/chip_20261126.json')); SQ = {int(s['qubit']): s for s in chip['single_qubits']}
CZF = {tuple(sorted(d['qubits'])): d['fidelity'] for d in chip['double_qubits'] if d['fidelity']}
T1 = np.array([SQ[p]['t1'] for p in PHYS]); T2 = np.array([SQ[p]['t2'] for p in PHYS]); F1 = np.array([SQ[p]['gate_fidelity'] for p in PHYS])
RO_MEAS = (np.array([0.0128, 0.0255, 0.0383, 0.395, 0.0078, 0.0156, 0.0348, 0.0241, 0.3177, 0.0106]),     # P(1|0) per position
           np.array([0.0615, 0.1175, 0.0343, 0.086, 0.0168, 0.0399, 0.0203, 0.2126, 0.0196, 0.0182]))     # P(0|1)
RO_CAL = (1 - np.array([SQ[p]['readout_fidelity'] for p in PHYS]),) * 2
FAM = {'dz': lambda t: (t, t, 1.0), 'zh': lambda t: (t, t, 0.95)}
def lam_of(code): return FAM[code[:2]](int(code[2:]) / 100)
def chan(lam):
    lx, ly, lz = lam; return [(1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4]
def moments(ops):
    """ASAP schedule; consecutive single-qubit gates on a qubit share one 40 ns slot (native_1q merges them)."""
    M = []; free = [0] * 10; last1q = [None] * 10
    def put(k, g):
        while len(M) <= k: M.append([])
        M[k].append(g)
    for g in ops:
        n, q, p = g; q = tuple(q)
        if n == 'BARRIER':
            m = max(free); free = [m] * 10; last1q = [None] * 10; continue
        if n == 'CZ':
            k = max(free[q[0]], free[q[1]]); put(k, g); free[q[0]] = free[q[1]] = k + 1; last1q[q[0]] = last1q[q[1]] = None
        else:
            a = q[0]
            if last1q[a] is not None: M[last1q[a]].append(g)
            else: k = free[a]; put(k, g); free[a] = k + 1; last1q[a] = k
    return M
def circuit(kind, lam, s_cz=1.0, s_phi=1.0, s_1q=1.0, dt=0.04, noise=True, twirl=None):
    d = SITE[kind]; mem = d['memory']; sysq = d['system']
    act = list(range(10))
    T2e = 1 / (1 / (2 * T1) + s_phi * np.clip(1 / T2 - 1 / (2 * T1), 0, None))
    lz = np.exp(-dt / T1); lx = np.exp(-dt / T2e); idle = np.stack([(1 - lz) / 4, (1 - lz) / 4, (1 + lz - 2 * lx) / 4], 1)
    c = stim.Circuit(); c.append('R', act)
    def run(ops):
        for Mo in moments(ops):
            sub = to_stim(Mo); c.__iadd__(sub)
            if not noise: continue
            touched1 = set()
            for n, q, p in Mo:
                if n == 'CZ':
                    c.append('DEPOLARIZE2', list(q), min(0.75, s_cz * 1.25 * (1 - CZF[tuple(sorted((PHYS[q[0]], PHYS[q[1]])))])))
                else: touched1.add(q[0])
            for a in touched1: c.append('DEPOLARIZE1', [a], s_1q * 1.5 * (1 - F1[a]))
            for a in act: c.append('PAULI_CHANNEL_1', [a], idle[a].tolist())
    run([tuple(g) for g in d['enc']])
    # memory window: one 1q slot (twirl on system, injected Paulis on memory)
    if twirl: c.append(twirl, [sysq])
    c.append('PAULI_CHANNEL_1', mem, chan(lam))
    if noise:
        for a in act: c.append('PAULI_CHANNEL_1', [a], idle[a].tolist())
    run([tuple(g) for g in d['dec']]); c.append('M', act)
    return c
def outcome_dist(kind, lam, shots=1_000_000, seed=0, **kw):
    bits = circuit(kind, lam, **kw).compile_sampler(seed=seed).sample(shots).astype(np.int64)
    return np.bincount(bits @ (1 << (9 - np.arange(10))), minlength=1024) / shots
def apply_readout(P, ro):
    e0, e1 = ro; P = P.reshape([2] * 10)
    for q in range(10):
        C = np.array([[1 - e0[q], e1[q]], [e0[q], 1 - e1[q]]])
        P = np.moveaxis(np.tensordot(C, np.moveaxis(P, q, 0), axes=1), 0, q)
    return P.reshape(-1)
def G_exact(P, kind):
    d = SITE[kind]; syn, B, nb = _tables(d['M'], d['n_syn']); out = []
    for l in 'XYZ':
        sg = 1 - 2 * B[l]; q = np.bincount(syn, weights=P, minlength=nb); A = np.bincount(syn, weights=P * sg, minlength=nb)
        ok = q > 1e-15; out.append(float(np.sum(A[ok] ** 2 / q[ok])))
    return np.array(out)
def predict(kind, code, ro=RO_MEAS, shots=1_000_000, seed=0, **kw):
    """Per letter: uniform twirl over {I, letter} on the system qubit (commutant of a single-qubit letter), as in expt_run.py."""
    lam = lam_of(code); P0 = apply_readout(outcome_dist(kind, lam, shots // 2, seed, **kw), ro); out = []
    for i, l in enumerate('XYZ'):
        P1 = apply_readout(outcome_dist(kind, lam, shots // 2, seed + 1 + i, twirl=l, **kw), ro)
        out.append(G_exact(0.5 * (P0 + P1), kind)[i])
    return np.array(out)
