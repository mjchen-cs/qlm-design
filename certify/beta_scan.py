import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, time; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from bbfam import get, deformed
from validate_mc import rand_letters
from mcfe import code_arrays, letter_paulis, logG_bound, logG_bound_pt
name, t = sys.argv[1], float(sys.argv[2])
tup = deformed(get(name)); garr = code_arrays(*tup[0]); sigs = rand_letters(tup, 3, 7); lam = (t, t, 0.95)
for beta in [1.25, 1.5, 2.0, 2.5, 3.0]:
    for i, (x, z) in enumerate(sigs):
        t0 = time.time()
        a, e, ti = logG_bound(letter_paulis(x, z), garr, lam, beta=beta, nsteps=60000, nchains=64, seed=1000 + i)
        p, pe, sw = logG_bound_pt(letter_paulis(x, z), garr, lam, beta=beta, ntemps=128, nsweep=6000, nburn=2000, seed=i)
        print(name, t, 'beta %.2f letter %d  AIS %.2f TI %.2f PT %.2f (swap %.2f) %.0fs' % (beta, i, a, ti, p, sw, time.time() - t0), flush=True)
