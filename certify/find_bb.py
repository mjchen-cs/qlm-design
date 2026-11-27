import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""enumerate small weight-6 bivariate bicycle codes with r <= 22 (exact-tractable)"""
import sys, itertools; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from ldpc import bb
found = {}
for l, mm in [(3,3),(4,3),(3,4),(5,3),(3,5),(4,4),(6,3),(3,6),(5,4),(6,4)]:
    terms = [('x',p) for p in range(l)] + [('y',p) for p in range(mm)]
    for A in itertools.combinations(terms, 3):
        for B in itertools.combinations(terms, 3):
            try: tup = bb(l, mm, list(A), list(B))
            except Exception: continue
            n = tup[0][0].shape[1]; r = tup[0][0].shape[0]; k = tup[1][0].shape[0]
            if k == 0 or r > 22: continue
            key = (n, k)
            if key not in found: found[key] = (l, mm, A, B, r); print(n, k, r, l, mm, A, B, flush=True)
