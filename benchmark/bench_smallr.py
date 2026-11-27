import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, time, json; sys.path.insert(0, f'{REPO}/learnmem_pkg')
import numpy as np, stim
from learnmem import smallr
lam = (0.6, 0.6, 0.6); out = []
def run(m, k, nl=16):
    np.random.seed(1000 + m + k); c = smallr.make(smallr.from_stim_tableau(stim.Tableau.random(m), k))
    L = c.letters(nl, 0); t0 = time.time(); c.prepare(L); mu = c.mu(lam)[0]; dt = (time.time() - t0) / nl
    row = dict(m=m, k=k, r=m - k, t_per_letter=dt, mu=mu); out.append(row); print(row, flush=True)
for r in (12, 14, 16, 18, 20, 22): run(2 * r, r, nl=16 if r < 22 else 6)            # rate 1/2: m = 2r
for m in (32, 64, 96, 128, 160): run(m, m - 16, nl=16)                              # fixed r = 16, growing m
json.dump(out, open('bench_smallr.json', 'w'), indent=1)
