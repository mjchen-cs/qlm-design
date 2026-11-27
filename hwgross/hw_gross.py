import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Coded learning memory along device channel curves: x = tau/T1, rho = T2/T1,
lam = (e^{-x/rho}, e^{-x/rho}, e^{-x}) * f_enc,  f_enc = (1 - 4e/3)^{2 d_enc}.
Reports g = tau/tau_Bell at which mu = 1/2 (storage-time gain over uncoded Bell pairs).
(a) exact: small BB[[24,8]] plain / deformed (optimised layer) / random [[24,8]];  (b) MC lower bound: deformed gross code."""
import sys, json, time; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify'); sys.path.insert(0, f'{REPO}/design')
import numpy as np, stim
from smallr import make, from_stim_tableau
from family_exact import codes
from opt_deform_lib import apply
from bbfam import get, deformed
from validate_mc import rand_letters
from mcfe import code_arrays, letter_paulis, logG_bound, logG_bound_pt
def lam_of(x, rho, f=1.0): a = np.exp(-x / rho) * f; return (a, a, np.exp(-x) * f)
def x_bell(rho): return np.log(4) / (1 + 2 / rho)
def x_lim(rho):
    lo, hi = 0, 5
    for _ in range(60):
        mid = (lo + hi) / 2; s = np.exp(-2 * mid) + 2 * np.exp(-2 * mid / rho)
        lo, hi = (mid, hi) if s > 1 else (lo, mid)
    return lo
def g_exact(c, rho, lo=0.5, hi=2.5, it=14):
    f = lambda g: c.mu(lam_of(g * x_bell(rho), rho))[0]
    if f(lo) < 0.5: return np.nan
    for _ in range(it):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) > 0.5 else (lo, mid)
    return lo
if __name__ == '__main__':
    mode = sys.argv[1]
    rhos = [0.12, 0.3, 0.5, 1.0]
    if mode == 'exact':
        o = json.load(open(f'{REPO}/certify/opt_deform.json')); out = []
        cs = {'BB[[24,8]] plain': codes['BB[[24,8]]'], 'BB[[24,8]] + optimised layer': apply(codes['BB[[24,8]]'], o['BB[[24,8]]']['choice'])}
        for s in range(3):
            np.random.seed(100 + s); cs['random [[24,8]] #%d' % s] = from_stim_tableau(stim.Tableau.random(24), 8)
        for name, tup in cs.items():
            c = make(tup); c.prepare(c.letters(200, 12345))
            row = dict(code=name, g={str(r): g_exact(c, r) for r in rhos}); out.append(row); print(row, flush=True)
        out.append(dict(code='limit Sum lam^2 = 1', g={str(r): x_lim(r) / x_bell(r) for r in rhos}))
        json.dump(out, open('hw_exact.json', 'w'), indent=1)
    else:
        grid = {0.12: [1.2, 1.35, 1.5], 0.3: [1.1, 1.2, 1.3], 0.5: [1.05, 1.15, 1.25], 1.0: [1.0, 1.1]}
        tup = deformed(get('[[144,12,12]]')); garr = code_arrays(*tup[0]); k = 12; sigs = rand_letters(tup, 12, 7); out = []
        for rho in rhos:
            for g in grid[rho]:
                lam = lam_of(g * x_bell(rho), rho); rows = []; t0 = time.time()
                for i, (x, z) in enumerate(sigs):
                    a, e, ti = logG_bound(letter_paulis(x, z), garr, lam, beta=1.5, nsteps=20000, nchains=64, seed=1000 + i)
                    p, pe, sw = logG_bound_pt(letter_paulis(x, z), garr, lam, beta=1.5, ntemps=64, nsweep=4000, nburn=1000, seed=i)
                    rows.append((a, ti, p))
                R = np.array(rows); cons = R.min(1)
                res = dict(rho=rho, g=g, lam=list(lam), mu_cons=float(np.exp(cons.mean() / k)), se=float(np.exp(cons.mean() / k) * cons.std() / np.sqrt(12) / k),
                           mu_max=float(np.exp(R.max(1).mean() / k)), spread=float((R.max(1) - R.min(1)).mean()))
                out.append(res); json.dump(out, open('hw_gross_mc.json', 'w'), indent=1)
                print(res, '%.0fs' % (time.time() - t0), flush=True)
