import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, time; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np, stim
from smallr import make, from_stim_tableau, pack
from cs_tight import bounds
from mcfe import code_arrays, letter_paulis, logG_bound
def rand_tuple(m, k, seed):
    np.random.seed(seed); T = stim.Tableau.random(m); return from_stim_tableau(T, k)
def rand_letters(tup, n, seed):
    (_, _), (lxx, lxz), (lzx, lzz) = tup; k = lxx.shape[0]; rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        b = rng.integers(0, 2, k); c = rng.integers(0, 2, k)
        if not (b.any() or c.any()): b[0] = 1
        out.append(((b @ lxx + c @ lzx) % 2, (b @ lxz + c @ lzz) % 2))
    return out
if __name__ == '__main__':
    m, k = 24, 10
    for lam in [(0.585,) * 3, (0.27, 0.27, 0.95), (0.23, 0.23, 0.98)]:
        tup = rand_tuple(m, k, 1); c = make(tup); garr = code_arrays(*tup[0])
        for (x, z) in rand_letters(tup, 3, 0):
            ex = bounds(c, (pack(x)[0], pack(z)[0]), lam, [(1, 1, 1)])[0]
            c.prepare([(pack(x)[0], pack(z)[0])]); exG = c.logG(lam)[0]
            t0 = time.time(); mc, err, ti = logG_bound(letter_paulis(x, z), garr, lam, nsteps=300, nchains=64)
            print(lam, 'exact lnG %.3f  exact 2lnT-lnU %.3f  MC %.3f +- %.3f  TI %.3f  (%.1fs)' % (exG, ex, mc, err, ti, time.time() - t0))
