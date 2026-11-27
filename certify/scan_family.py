import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""BB family + random local Clifford layer, (t,t,0.95): conservative variational lower bound on mu (beta=1.5),
per letter min over AIS / TI / PT-TI; spread recorded as convergence diagnostic."""
import sys, time, json; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np
from bbfam import get, deformed
from validate_mc import rand_letters
from mcfe import code_arrays, letter_paulis, logG_bound, logG_bound_pt
names = sys.argv[1].split(';')
ts = [float(x) for x in sys.argv[2].split(',')]
nsig = int(sys.argv[3]) if len(sys.argv) > 3 else 12
beta = 1.5
try: out = json.load(open('scan_family.json'))
except Exception: out = []
for name in names:
    tup = deformed(get(name)); garr = code_arrays(*tup[0]); k = tup[1][0].shape[0]; sigs = rand_letters(tup, nsig, 7)
    for t in ts:
        rows = []; t0 = time.time(); lam = (t, t, 0.95)
        for i, (x, z) in enumerate(sigs):
            a, e, ti = logG_bound(letter_paulis(x, z), garr, lam, beta=beta, nsteps=20000, nchains=64, seed=1000 + i)
            p, pe, sw = logG_bound_pt(letter_paulis(x, z), garr, lam, beta=beta, ntemps=64, nsweep=4000, nburn=1000, seed=i)
            rows.append((a, ti, p))
        R = np.array(rows); cons = R.min(1)
        res = dict(code=name, t=t, beta=beta, nsig=nsig, mu_cons=float(np.exp(cons.mean() / k)),
                   se=float(np.exp(cons.mean() / k) * cons.std() / np.sqrt(len(cons)) / k),
                   mu_max=float(np.exp(R.max(1).mean() / k)), spread=float((R.max(1) - R.min(1)).mean()), per_letter=R.tolist())
        out.append(res); json.dump(out, open('scan_family.json', 'w'), indent=1)
        print(name, 't %.2f mu_cons %.4f +- %.4f  (mu_max %.4f, mean spread %.2f)  %.0fs' % (t, res['mu_cons'], res['se'], res['mu_max'], res['spread'], time.time() - t0), flush=True)
