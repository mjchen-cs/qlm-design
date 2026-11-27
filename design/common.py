import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/item1')
import numpy as np, stim
from smallr import *
from brickwork import code_from_positions, data_positions, brickwork_tableau
def threshold_noise(c, noise, it=12):
    """noise = ('depol',) -> eta*;  ('bias', lZ) -> t*"""
    if noise[0] == 'depol': f = lambda x: c.mu((x, x, x))[0]; lo, hi = 0.45, 0.85
    else: f = lambda x: c.mu((x, x, noise[1]))[0]; lo, hi = 0.0, 0.9
    if f(hi) < .5: return np.nan
    for _ in range(it):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < .5 else (lo, mid)
    return (lo + hi) / 2
def prep(tup, noise, nsig=100, seed=0):
    c = make(tup); c.prepare(c.letters(nsig, seed), depol_only=(noise[0] == 'depol')); return c
def alltoall_tableau(m, d, rng):
    T = stim.Tableau(m)
    for t in range(d):
        perm = rng.permutation(m)
        for i in range(0, m - 1, 2): T.append(stim.Tableau.random(2), [int(perm[i]), int(perm[i + 1])])
    return T
def grid_tableau(m, d, rng):
    """2D nearest-neighbour brickwork on an L x W grid (m = L*W), cycling through 4 edge directions/parities"""
    W = int(np.floor(np.sqrt(m)))
    while m % W: W -= 1
    L = m // W; idx = lambda x, y: x * W + y; T = stim.Tableau(m)
    for t in range(d):
        dirn, par = (t % 4) // 2, t % 2
        if dirn == 0:   # horizontal bonds (y, y+1)
            pairs = [(idx(x, y), idx(x, y + 1)) for x in range(L) for y in range(par, W - 1, 2)]
        else:           # vertical bonds (x, x+1)
            pairs = [(idx(x, y), idx(x + 1, y)) for y in range(W) for x in range(par, L - 1, 2)]
        for a, b in pairs: T.append(stim.Tableau.random(2), [a, b])
    return T
