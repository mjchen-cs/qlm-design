import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Feasibility: MC variational bound vs exact on 2D low-depth circuit codes (m=24, k=6, r=18), noise (0.3,0.3,0.95)"""
import sys, time; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/design'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from common import *
from cs_tight import bounds
from mcfe import code_arrays, letter_paulis, logG_bound, logG_bound_pt
def unpack(w, m):
    b = np.unpackbits(np.asarray(w, '>u8').view(np.uint8))[::-1]   # inverse of smallr.pack bit order
    return b
def tuple_code(T, data):
    return code_from_positions(T, data)
m, k = 24, 6; rng = np.random.default_rng(3); data = data_positions(m, k); lam = (0.3, 0.3, 0.95)
for d in [4, 8, 12]:
    tup = code_from_positions(grid_tableau(m, d, rng), data); c = make(tup); garr = code_arrays(*tup[0])
    supp = garr[2]; (_, _), (lxx, lxz), (lzx, lzz) = tup
    rr = np.random.default_rng(1); ex, mc, pt = [], [], []
    for i in range(4):
        b = rr.integers(0, 2, k); cc = rr.integers(0, 2, k); b[0] = 1
        x = (b @ lxx + cc @ lzx) % 2; z = (b @ lxz + cc @ lzz) % 2
        from smallr import pack
        s = (pack(x)[0], pack(z)[0]); ex.append(bounds(c, s, lam, [(1.5,) * 3])[0])
        a, e, ti = logG_bound(letter_paulis(x, z), garr, lam, beta=1.5, nsteps=20000, nchains=64, seed=i)
        p, pe, sw = logG_bound_pt(letter_paulis(x, z), garr, lam, beta=1.5, ntemps=64, nsweep=4000, nburn=1000, seed=i)
        mc.append(min(a, ti)); pt.append(p)
    print('d=%d  mean gen weight %.1f   exact bound %s   AIS/TI %s   PT %s' % (d, supp.mean(), np.round(ex, 2), np.round(mc, 2), np.round(pt, 2)), flush=True)
