import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from ldpc import bb
from deform import hadamard, ysw
X, Y = 'x', 'y'
FAMILY = {   # Bravyi et al., Nature 627, 778 (2024), Table 1
 '[[72,12,6]]':   (6, 6,  [(X,3),(Y,1),(Y,2)], [(Y,3),(X,1),(X,2)]),
 '[[90,8,10]]':   (15, 3, [(X,9),(Y,1),(Y,2)], [(Y,0),(X,2),(X,7)]),
 '[[108,8,10]]':  (9, 6,  [(X,3),(Y,1),(Y,2)], [(Y,3),(X,1),(X,2)]),
 '[[144,12,12]]': (12, 6, [(X,3),(Y,1),(Y,2)], [(Y,3),(X,1),(X,2)]),
 '[[288,12,18]]': (12, 12,[(X,3),(Y,2),(Y,7)], [(Y,3),(X,1),(X,2)]),
}
def get(name): return bb(*FAMILY[name])
def deformed(tup, seed=1):
    m = tup[0][0].shape[1]; rng = np.random.default_rng(seed)
    return ysw(hadamard(tup, rng.random(m) < 0.5), rng.random(m) < 0.5)
if __name__ == '__main__':
    for n in FAMILY:
        t = get(n); print(n, 'm', t[0][0].shape[1], 'r', t[0][0].shape[0], 'k', t[1][0].shape[0])
