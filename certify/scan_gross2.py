import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Deformed gross code [[144,12,12]], (t,t,0.95): variational lower bound on mu, three estimators per letter (AIS, TI, PT-TI);
the conservative value per letter is the minimum of the three."""
import sys, time, json; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from scan_gross_lib import deformed
from validate_mc import rand_letters
from mcfe import code_arrays, letter_paulis, logG_bound, logG_bound_pt
tup = deformed(1); garr = code_arrays(*tup[0]); k = 12; sigs = rand_letters(tup, 12, 7)
out = []
for t in [0.30, 0.34, 0.38, 0.26]:
    for beta in [1.5, 1.0]:
        rows = []; t0 = time.time()
        for i, (x, z) in enumerate(sigs):
            lam = (t, t, 0.95)
            a, e, ti = logG_bound(letter_paulis(x, z), garr, lam, beta=beta, nsteps=20000, nchains=64, seed=1000 + i)
            p, pe, sw = logG_bound_pt(letter_paulis(x, z), garr, lam, beta=beta, ntemps=64, nsweep=4000, nburn=1000, seed=i)
            rows.append((a, ti, p))
        R = np.array(rows); cons = R.min(1)
        res = dict(t=t, beta=beta, mu_AIS=float(np.exp(R[:, 0].mean() / k)), mu_TI=float(np.exp(R[:, 1].mean() / k)),
                   mu_PT=float(np.exp(R[:, 2].mean() / k)), mu_cons=float(np.exp(cons.mean() / k)),
                   se_cons=float(np.exp(cons.mean() / k) * cons.std() / np.sqrt(len(cons)) / k), per_letter=R.tolist())
        out.append(res); json.dump(out, open('scan_gross2.json', 'w'), indent=1)
        print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in res.items() if kk != 'per_letter'}, '%.0fs' % (time.time() - t0), flush=True)
