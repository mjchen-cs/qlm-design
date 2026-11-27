import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, sim2
from sim import load_chip
SQ, CZ, avail = load_chip(); lam = (0.5, 0.5, 0.95)
import copy
def run(label, SQx, scale, t2q):
    old = sim2.build_circuit.__defaults__
    sim2.build_circuit.__defaults__ = (True, t2q, 0.03, scale)
    out = []
    for kind in ('css', 'xzzx'):
        G, m = sim2.predict(kind, lam, SQx, CZ, shots=120000, scale=scale); out.append((kind, round(m, 3), np.round(G, 3)))
    sim2.build_circuit.__defaults__ = old; print(label, out, flush=True)
SQ_noT = copy.deepcopy(SQ)
for q in SQ_noT: SQ_noT[q]['t1'] = 1e9; SQ_noT[q]['t2'] = 1e9
SQ_echo = copy.deepcopy(SQ)
for q in SQ_echo: SQ_echo[q]['t2'] = min(3.06 * SQ[q]['t2'], 2 * SQ[q]['t1'])
SQ_noRO = copy.deepcopy(SQ)
run('all noise, 100 ns layers      ', SQ, 1.0, 0.1)
run('gates only (no idle)          ', SQ_noT, 1.0, 0.1)
run('idle only (no gate error)     ', SQ, 0.0, 0.1)
run('all noise, 50 ns layers       ', SQ, 1.0, 0.05)
run('echo (T2 x3.06), 50 ns layers ', SQ_echo, 1.0, 0.05)
run('echo, 50 ns, CZ error x0.5    ', SQ_echo, 0.5, 0.05)
