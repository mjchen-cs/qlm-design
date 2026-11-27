import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from smallr import make, pack
from family_exact import codes
from deform import hadamard, ysw
from validate_mc import rand_letters
from cs_tight import bounds
tup = codes['BB[[30,8]]']; m = 30; rng = np.random.default_rng(0)
td = ysw(hadamard(tup, rng.random(m) < 0.5), rng.random(m) < 0.5); c = make(td); k = c.k
grid = [(b,) * 3 for b in (0.5, 1.0, 1.5, 2.0, 3.0)] + [(1.0, 1.0, 2.0), (2.0, 2.0, 1.0), (1.5, 1.5, 3.0), (3.0, 3.0, 1.5)]
for lam in [(0.456, 0.456, 0.910), (0.40, 0.40, 0.93), (0.30, 0.30, 0.95)]:
    ex, B = [], []
    for x, z in rand_letters(td, 8, 7):
        s = (pack(x)[0], pack(z)[0]); c.prepare([s]); ex.append(c.logG(lam)[0]); B.append(bounds(c, s, lam, grid))
    ex = np.array(ex); B = np.array(B); mu = lambda v: np.exp(v.mean() / k)
    print(lam, 'exact %.4f' % mu(ex), ' '.join('%s:%.4f' % (g, mu(B[:, j])) for j, g in enumerate(grid)), flush=True)
