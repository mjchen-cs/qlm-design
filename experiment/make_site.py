import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Generate site.json (gate lists in NC format on positions 0..9, physical qubits, decode matrices) for expt_run.py.
Verified here with stim (decode matrices) and with the NC exact simulator (noiseless outcome = all zeros)."""
import sys, json; sys.path.insert(0, f'{REPO}/experiment'); sys.path.insert(0, f'{REPO}/experiment/nc_hardware')
import numpy as np, stim
from build import prep_circuit, target_stabs
from circuits import outcome_probs, native_1q, check_native, ENCODERS
R = json.load(open('route_best.json')); place0 = {int(k): v for k, v in R['place'].items()}
phys = [place0[j] for j in range(10)]; pos = {p: i for i, p in enumerate(phys)}
PI = float(np.pi)
T1 = {'H': [('H', ())], 'S': [('S', ())], 'S_DAG': [('SDG', ())], 'SQRT_Z': [('S', ())], 'SQRT_Z_DAG': [('SDG', ())],
      'X': [('X', ())], 'Z': [('RZ', (PI,))], 'Y': [('RZ', (PI,)), ('X', ())],
      'SQRT_X': [('RX', (PI / 2,))], 'SQRT_X_DAG': [('RX', (-PI / 2,))]}
def inv_op(g):
    n, q, p = g
    if n in ('H', 'X', 'CZ', 'BARRIER'): return g
    if n == 'S': return ('SDG', q, ())
    if n == 'SDG': return ('S', q, ())
    if n in ('RZ', 'RX', 'RY'): return (n, q, (-p[0],))
    raise ValueError(n)
def inverse(ops): return [inv_op(g) for g in reversed(ops)]
def swap(a, b):
    cx = lambda c, t: [('H', (t,), ()), ('CZ', (c, t), ()), ('H', (t,), ())]
    return cx(a, b) + cx(b, a) + cx(a, b)
def code_site(kind):
    prep, edges, _ = prep_circuit(kind)
    ops = [('H', (i,), ()) for i in range(10)]
    place = dict(place0)
    for g, p, q in R['ops']:
        a, b = pos[p], pos[q]
        if g == 'CZ': ops.append(('CZ', (a, b), ()))
        else:
            ops += swap(a, b); inv = {v: k for k, v in place.items()}; la, lb = inv[p], inv[q]; place[la], place[lb] = q, p
    fpos = {j: pos[place[j]] for j in range(10)}           # logical -> final position
    for ins in prep:
        if ins.name in ('RX', 'CZ'): continue
        for t in ins.targets_copy():
            for n, prm in T1[ins.name]: ops.append((n, (fpos[t.value],), prm))
    return ops, fpos
def to_stim(ops):
    c = stim.Circuit(); c.append('I', list(range(10))); m = {'H': 'H', 'S': 'S', 'SDG': 'S_DAG', 'X': 'X', 'CZ': 'CZ'}
    for n, q, p in ops:
        if n in m: c.append(m[n], list(q))
        elif n == 'RZ' and abs(abs(p[0]) - PI) < 1e-9: c.append('Z', list(q))
        elif n == 'RX': c.append('SQRT_X' if p[0] > 0 else 'SQRT_X_DAG', list(q))
        elif n == 'BARRIER': pass
        else: raise ValueError((n, p))
    return c
def decode_matrix(ops, targets):
    Tinv = stim.Tableau.from_circuit(to_stim(ops)).inverse(); M = []
    for t in targets:
        x, z = Tinv(t).to_numpy(); assert not x.any(), 'target not in stabilizer group'; M.append(z.astype(int).tolist())
    return M
def lift(ps, fpos):   # PauliString on logical labels -> positions
    s = ['_'] * 10
    for j in range(10): s[fpos[j]] = '_XYZ'[ps[j]]
    return stim.PauliString(''.join(s))
site = dict(phys=phys)
for kind, name in (('css', 'css9'), ('xzzx', 'xzzx9')):
    enc, fpos = code_site(kind); S, XX, ZZ = target_stabs(kind)
    M = decode_matrix(enc, [lift(s, fpos) for s in S] + [lift(XX, fpos), lift(ZZ, fpos)])
    site[name] = dict(enc=enc, dec=inverse(enc), system=fpos[0], memory=[fpos[j] for j in range(1, 10)], M=M, n_syn=8)
# bare Bell pair on positions (0, 1) = physical (place0[0], place0[1]) -- adjacent coupler (CZ edge (0,1) of the graph)
benc = [(n, q, p) for n, q, p in ENCODERS['bare']]
Sb = [stim.PauliString('XX' + '_' * 8), stim.PauliString('ZZ' + '_' * 8)]
site['bare'] = dict(enc=benc, dec=list(reversed(benc)), system=0, memory=[1], M=decode_matrix(benc, Sb), n_syn=0)
# checks: noiseless encode+decode = identity on |0..0>, native compilation exact
for k in ('css9', 'xzzx9', 'bare'):
    p = outcome_probs(site[k]['enc'] + site[k]['dec'], 10); assert abs(p[0] - 1) < 1e-9, k
    print(k, 'enc+dec identity OK; native TV', round(check_native(site[k]['enc'] + site[k]['dec'], 10), 12),
          'CZ', sum(g == 'CZ' for g, _, _ in site[k]['enc']), 'system pos', site[k]['system'], 'memory', site[k]['memory'])
json.dump(site, open(f'{REPO}/experiment/site.json', 'w'), indent=0)
