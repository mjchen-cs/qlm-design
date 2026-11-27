import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Exact comparison: small hardware-type qLDPC codes (BB weight-6, HGP) vs random Clifford codes of the same [[m,k]]."""
import sys, json, time; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify'); sys.path.insert(0, f'{REPO}/design')
import numpy as np, stim
from smallr import make, from_stim_tableau
from ldpc import bb, hgp, random_ldpc_H
from common import threshold_noise
X, Y = 'x', 'y'
codes = {
 'BB[[18,4]]':  bb(3,3,[(X,0),(X,1),(X,2)],[(X,0),(X,1),(Y,1)]),
 'BB[[18,8]]':  bb(3,3,[(X,0),(X,1),(X,2)],[(X,0),(Y,1),(Y,2)]),
 'BB[[24,4]]':  bb(4,3,[(X,0),(Y,1),(Y,2)],[(X,1),(Y,1),(Y,2)]),
 'BB[[24,8]]':  bb(4,3,[(X,0),(Y,1),(Y,2)],[(X,2),(Y,1),(Y,2)]),
 'BB[[30,8]]':  bb(5,3,[(X,0),(Y,1),(Y,2)],[(X,1),(X,4),(Y,1)]),
 'HGP[[25,1]]': hgp(np.array([[1,1,0,0,0],[0,1,1,0,0],[0,0,1,1,0],[0,0,0,1,1]]), np.array([[1,1,0],[0,1,1]])),
 'HGP[[34,10]]': hgp(random_ldpc_H(3,5,2,np.random.default_rng(3)), random_ldpc_H(3,5,2,np.random.default_rng(3))),
}
def rand_code(m, k, seed):
    np.random.seed(seed); return from_stim_tableau(stim.Tableau.random(m), k)
def thr(tup, noise, nsig=20):
    c = make(tup); c.prepare(c.letters(nsig, 0), depol_only=(noise[0] == 'depol')); return threshold_noise(c, noise, it=10), c
def main():
  out = []
  for name, tup in codes.items():
    m = tup[0][0].shape[1]; r = tup[0][0].shape[0]; k = tup[1][0].shape[0]
    if r > 24: print('skip', name, r); continue
    for noise in [('depol',), ('bias', 0.95)]:
        t0 = time.time(); t_code, c = thr(tup, noise)
        lamref = (0.6,)*3 if noise[0] == 'depol' else (0.3, 0.3, 0.95)
        if noise[0] != 'depol': c.prepare(c.letters(20, 0))
        mu_code = c.mu(lamref)[0]
        rt, rmu = [], []
        for s in range(3):
            tr, cr = thr(rand_code(m, k, 100 + s), noise); rt.append(tr)
            if noise[0] != 'depol': cr.prepare(cr.letters(20, 0))
            rmu.append(cr.mu(lamref)[0])
        row = dict(code=name, m=m, k=k, r=r, noise=noise, thr_code=t_code, thr_random=float(np.nanmedian(rt)),
                   mu_code=mu_code, mu_random=float(np.median(rmu)), lamref=lamref)
        out.append(row); print(row, '%.0fs' % (time.time() - t0), flush=True)
        json.dump(out, open('family_exact.json', 'w'), indent=1)
if __name__ == '__main__': main()
