import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, copy; sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, sim2
from sim import load_chip
SQ, CZ, avail = load_chip(f'{REPO}/experiment/chip_20261126.json')
SQe = copy.deepcopy(SQ)
for q in SQe: SQe[q]['t2'] = min(3.06 * SQ[q]['t2'], 2 * SQ[q]['t1'])
sim2.build_circuit.__defaults__ = (True, 0.04, 0.04 / 3, 1.0)      # CZ layer 40 ns; local layer = 3*t1q = 40 ns
rows = []
for label, S in (('no echo', SQ), ('ideal echo (T2x3.06)', SQe)):
    for t in (0.40, 0.50, 0.60):
        lam = (t, t, 0.95); line = [label, t]
        for kind in ('css', 'xzzx'):
            res = [sim2.predict(kind, lam, S, CZ, shots=160000, seed=s) for s in range(3)]
            G = np.mean([r[0] for r in res], 0); sd = np.std([r[0] for r in res], 0); mu = np.mean([r[1] for r in res])
            line += [kind, round(mu, 3), np.round(G, 3), np.round(sd, 4)]
        print(line, flush=True)
