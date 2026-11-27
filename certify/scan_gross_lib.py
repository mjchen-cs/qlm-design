import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""MC lower bound on mu for locally-deformed IBM gross code [[144,12,12]] under (t,t,0.95); pick best of 3 deformations at t=0.30"""
import sys, time, json; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from ldpc import bb
from deform import hadamard, ysw
from validate_mc import rand_letters
from mcfe import code_arrays, letter_paulis, logG_bound
X, Y = 'x', 'y'
g = bb(12, 6, [(X,3),(Y,1),(Y,2)], [(Y,3),(X,1),(X,2)]); m, k = 144, 12
def deformed(seed):
    rng = np.random.default_rng(seed); return ysw(hadamard(g, rng.random(m) < 0.5), rng.random(m) < 0.5)
