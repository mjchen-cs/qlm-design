import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Tightness of variational Cauchy-Schwarz bounds on G_sigma (small r, exact enumeration).
w_s = Fourier of phi(g) = prod_a lam_a^{beta_a n_a(g sigma)}:  G >= N^2/Dn,
N = sum_g lam(g s) phi(g),  Dn = sum_{g,h} lam(g) phi(h) phi(gh).  beta=(1,1,1) -> T^2/U."""
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/design')
import numpy as np, stim
from smallr import make, from_stim_tableau, wht
from scipy.optimize import minimize
def rand_code(m, k, seed):
    rng = np.random.default_rng(seed); T = stim.Tableau.random(m)
    return make(from_stim_tableau(T, k))
def bounds(c, sig, lam, betas):
    lam = np.asarray(lam, float); c0 = np.stack(c.counts()); cs = np.stack(c.counts(*sig))
    P = lambda cnt, e: np.prod([lam[a] ** (e[a] * cnt[a]) for a in range(3)], 0)
    lg0 = P(c0, (1, 1, 1)); out = []
    for b in betas:
        phi = P(cs, b); N = np.sum(P(cs, (1, 1, 1)) * phi)
        C = wht(wht(phi) ** 2) / 2 ** c.r; Dn = np.sum(lg0 * C)
        out.append(2 * np.log(N) - np.log(Dn))
    return np.array(out)
def exactlogG(c, sig, lam):
    c.prepare([sig]); return c.logG(lam)[0]
if __name__ == '__main__':
    m, k = 24, 10
    for noise, lam in [('depol 0.585', (0.585,) * 3), ('bias (.27,.27,.95)', (0.27, 0.27, 0.95)), ('bias (.23,.23,.98)', (0.23, 0.23, 0.98))]:
        res = []
        for seed in range(3):
            c = rand_code(m, k, seed); sigs = c.letters(30, seed)
            ex = np.array([exactlogG(c, s, lam) for s in sigs])
            grid = [(1, 1, 1), (2, 2, 2), (1, 1, 2), (1, 1, 3), (1, 1, 5), (2, 2, 4), (1.5, 1.5, 1.5), (0.5, 0.5, 1)]
            B = np.array([bounds(c, s, lam, grid) for s in sigs])   # nsig x ngrid
            mu = lambda lg: np.exp(lg.mean() / k)
            res.append([mu(ex)] + [mu(B[:, j]) for j in range(len(grid))])
        res = np.array(res).mean(0)
        print(noise, ' exact mu %.4f' % res[0], ' | ', '  '.join('b%s:%.4f' % (str(g), v) for g, v in zip(grid, res[1:])))
