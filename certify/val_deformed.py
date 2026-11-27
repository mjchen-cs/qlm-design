import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Exact vs MC variational lower bound on locally deformed small BB codes under bias"""
import sys, time; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from smallr import make, pack
from family_exact import codes
from deform import hadamard, ysw
from validate_mc import rand_letters
from cs_tight import bounds
from mcfe import code_arrays, letter_paulis, logG_bound
for name in ['BB[[24,8]]', 'BB[[30,8]]']:
    tup = codes[name]; m = tup[0][0].shape[1]; rng = np.random.default_rng(0)
    td = ysw(hadamard(tup, rng.random(m) < 0.5), rng.random(m) < 0.5); c = make(td); k = c.k; garr = code_arrays(*td[0])
    sigs = rand_letters(td, 8, 7)
    for t in [0.26, 0.30, 0.34]:
        lam = (t, t, 0.95); ex, b1, b15, mc1, mc15 = [], [], [], [], []
        for i, (x, z) in enumerate(sigs):
            s = (pack(x)[0], pack(z)[0]); c.prepare([s]); ex.append(c.logG(lam)[0])
            bb_ = bounds(c, s, lam, [(1, 1, 1), (1.5, 1.5, 1.5)]); b1.append(bb_[0]); b15.append(bb_[1])
            for beta, lst in [(1.0, mc1), (1.5, mc15)]:
                a, e, ti = logG_bound(letter_paulis(x, z), garr, lam, beta=beta, nsteps=20000, nchains=64, seed=10 + i)
                lst.append(min(a, ti))
        mu = lambda v: np.exp(np.mean(v) / k)
        print(name, 't %.2f exact %.4f | exact bound b1 %.4f b1.5 %.4f | MC b1 %.4f b1.5 %.4f' % (t, mu(ex), mu(b1), mu(b15), mu(mc1), mu(mc15)), flush=True)
