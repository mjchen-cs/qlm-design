import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from smallr import make
from family_exact import codes
from genie import mu_genie_exact
for name in ['BB[[18,4]]', 'BB[[18,8]]', 'BB[[24,8]]', 'HGP[[34,10]]']:
    tup = codes[name]; c = make(tup); sigs = c.letters(20, 0)
    for lam in [(0.3, 0.3, 0.95), (0.4, 0.4, 0.95), (0.5,0.5,0.95), (0.6,)*3, (0.65,)*3]:
        c.prepare(sigs); ex = c.mu(lam)[0]; ub, ub2 = mu_genie_exact(c, sigs, lam, nx=100)
        print(name, lam, 'exact %.4f  genie UB %.4f (+2se %.4f)' % (ex, ub, ub2), flush=True)
