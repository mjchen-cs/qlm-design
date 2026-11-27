import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np, json
from smallr import make, pack
from ldpc import hgp, random_ldpc_H
from validate_mc import rand_letters
from cs_tight import bounds
grid = [(b,b,b) for b in (1, 2, 3, 4, 6)]
codes = [('HGP(3x5,w2)^2', hgp(random_ldpc_H(3,5,2,np.random.default_rng(3)), random_ldpc_H(3,5,2,np.random.default_rng(3)))),
         ('HGP(3x4)x(3x5)', hgp(random_ldpc_H(3,4,2,np.random.default_rng(5)), random_ldpc_H(3,5,2,np.random.default_rng(6))))]
out = []
for name, tup in codes:
    r = tup[0][0].shape[0]; print(name, 'm', tup[0][0].shape[1], 'r', r, 'k', tup[1][0].shape[0], flush=True)
    if r > 24: continue
    c = make(tup)
    for lam in [(0.6,)*3, (0.3,0.3,0.95), (0.25,0.25,0.98)]:
        sigs = rand_letters(tup, 6, 1); ex = []; B = []
        for x, z in sigs:
            s = (pack(x)[0], pack(z)[0]); c.prepare([s]); ex.append(c.logG(lam)[0]); B.append(bounds(c, s, lam, grid))
        ex = np.array(ex); B = np.array(B); mu = lambda v: float(np.exp(v.mean()/c.k))
        row = dict(code=name, lam=lam, exact=mu(ex), bounds={str(g[0]): mu(B[:, j]) for j, g in enumerate(grid)}); out.append(row)
        print('  ', row, flush=True)
json.dump(out, open('tight2.json', 'w'), indent=1)
