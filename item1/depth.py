import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/item1')
import numpy as np, stim
from smallr import *
from brickwork import code_from_positions, data_positions, brickwork_tableau
from explore import mu_and_bound
def alltoall_tableau(m, d, rng):
    T = stim.Tableau(m)
    for t in range(d):
        perm = rng.permutation(m)
        for i in range(0, m - 1, 2): T.append(stim.Tableau.random(2), [int(perm[i]), int(perm[i + 1])])
    return T
rng = np.random.default_rng(2); lam = (0.6, 0.6, 0.6)
for m in (16, 24, 32):
    k = m // 2; dense = []
    for s in range(3):
        c = make(code_from_positions(stim.Tableau.random(m), data_positions(m, k))); c.prepare(c.letters(60, s)); dense.append(mu_and_bound(c, lam)[0])
    line = f"m={m:2d} k={k:2d}  dense {np.median(dense):.4f} | all-to-all depth:"
    for d in (2, 3, 4, 6, 8):
        v = []
        for s in range(3):
            c = make(code_from_positions(alltoall_tableau(m, d, rng), data_positions(m, k))); c.prepare(c.letters(60, s)); v.append(mu_and_bound(c, lam)[0])
        line += f"  d{d}:{np.median(v):.4f}"
    line += " | 1D brickwork:"
    for d in (4, 8, 16):
        v = []
        for s in range(3):
            c = make(code_from_positions(brickwork_tableau(m, d, rng), data_positions(m, k))); c.prepare(c.letters(60, s)); v.append(mu_and_bound(c, lam)[0])
        line += f"  d{d}:{np.median(v):.4f}"
    print(line, flush=True)
