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
