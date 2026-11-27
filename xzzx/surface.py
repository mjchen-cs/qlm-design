import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Rotated surface code [[d^2,1,d]] (CSS) and its XZZX deformation (Hadamard on one checkerboard sublattice)."""
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from ldpc import css
from deform import hadamard
def rotated(d):
    q = lambda i, j: i * d + j
    HX, HZ = [], []
    for i in range(-1, d):
        for j in range(-1, d):
            qs = [q(a, b) for a in (i, i + 1) for b in (j, j + 1) if 0 <= a < d and 0 <= b < d]
            typ = 'X' if (i + j) % 2 == 0 else 'Z'
            inside = (0 <= i < d - 1) and (0 <= j < d - 1)
            if not inside:
                if len(qs) != 2: continue
                if typ == 'X' and not (i == -1 or i == d - 1): continue   # X boundary plaquettes on top/bottom
                if typ == 'Z' and not (j == -1 or j == d - 1): continue   # Z boundary plaquettes on left/right
            row = np.zeros(d * d, int); row[qs] = 1
            (HX if typ == 'X' else HZ).append(row)
    return css(np.array(HX), np.array(HZ))
def xzzx(d):
    tup = rotated(d); mask = np.array([(i + j) % 2 == 1 for i in range(d) for j in range(d)])
    return hadamard(tup, mask)
if __name__ == '__main__':
    for d in (3, 5):
        t = rotated(d); print(d, 'r', t[0][0].shape[0], 'k', t[1][0].shape[0])
