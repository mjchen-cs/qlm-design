import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Optimise single-qubit Clifford deformations of small BB codes under (t,t,0.95) (exact):
random search + greedy hill climbing on mu(0.30,0.30,0.95); report threshold t*."""
import sys, json; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify'); sys.path.insert(0, f'{REPO}/design')
import numpy as np
from smallr import make
from family_exact import codes
from common import threshold_noise
# the 6 single-qubit Cliffords modulo Paulis act on (x,z) as the 6 invertible 2x2 binary matrices
MATS = [np.array(a, np.uint8) for a in ([[1,0],[0,1]], [[0,1],[1,0]], [[1,1],[0,1]], [[1,0],[1,1]], [[0,1],[1,1]], [[1,1],[1,0]])]
def apply(tup, choice):
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup
    def f(a, b):
        a2, b2 = a.copy(), b.copy()
        for i, cidx in enumerate(choice):
            M = MATS[cidx]; a2[:, i] = (M[0, 0] * a[:, i] + M[1, 0] * b[:, i]) % 2; b2[:, i] = (M[0, 1] * a[:, i] + M[1, 1] * b[:, i]) % 2
        return a2, b2
    return f(sx, sz), f(lxx, lxz), f(lzx, lzz)
def score(tup, lam=(0.30, 0.30, 0.95)):
    c = make(tup); c.prepare(c.letters(20, 0)); return c.mu(lam)[0], c
out = {}
for name in ['BB[[18,8]]', 'BB[[24,8]]']:
    tup = codes[name]; m = tup[0][0].shape[1]; rng = np.random.default_rng(0)
    best = None; rnd = []
    for trial in range(30):
        ch = rng.integers(0, 6, m); s, _ = score(apply(tup, ch)); rnd.append(s)
        if best is None or s > best[0]: best = (s, ch.copy())
    s, ch = best
    for sweep in range(3):                       # greedy single-qubit moves
        improved = False
        for i in range(m):
            for cidx in range(6):
                if cidx == ch[i]: continue
                ch2 = ch.copy(); ch2[i] = cidx; s2, _ = score(apply(tup, ch2))
                if s2 > s + 1e-6: s, ch, improved = s2, ch2, True
        print(name, 'sweep', sweep, 'mu', round(s, 4), flush=True)
        if not improved: break
    c = make(apply(tup, ch)); c.prepare(c.letters(20, 0)); th = threshold_noise(c, ('bias', 0.95), it=10)
    cr = make(apply(tup, best[1])); cr.prepare(cr.letters(20, 0))
    out[name] = dict(mu_random_deform_median=float(np.median(rnd)), mu_random_deform_best=float(best[0]), mu_opt=float(s),
                     t_opt=float(th), choice=ch.tolist())
    print(name, out[name], flush=True)
    json.dump(out, open('opt_deform.json', 'w'), indent=1)
