import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Runtime of exact methods for the letter factors of random [[m, m/2]] codes, depolarizing eta = 0.6:
  brute force (enumerate 4^m errors), joint WHT (exact_codes, 2^(m+k)), stabilizer-group WHT (smallr, 2^r).
All three must agree; timing = full mu (all 4^k letters for brute/joint; 64 sampled letters for smallr, time per letter reported)."""
import sys, time, json; sys.path.insert(0, f'{REPO}/learnmem_pkg'); sys.path.insert(0, f'{REPO}/theory')
import numpy as np, stim
from learnmem import exact, smallr
def brute(stabs, lx, lz, lam):
    """enumerate all 4^m Pauli errors (vectorised in chunks); return P(L, s) table"""
    m = len(stabs[0]); r, k = len(stabs), len(lx); lX, lY, lZ = lam
    p1 = np.array([(1+lX+lY+lZ)/4, (1+lX-lY-lZ)/4, (1-lX+lY-lZ)/4, (1-lX-lY+lZ)/4])   # I X Y Z
    gens = list(stabs) + list(lx) + list(lz)
    gx = np.array([[1 if g[i] in (1, 2) else 0 for i in range(m)] for g in gens], np.int64)   # stim: 1=X 2=Y 3=Z
    gz = np.array([[1 if g[i] in (2, 3) else 0 for i in range(m)] for g in gens], np.int64)
    P = np.zeros((4 ** k, 2 ** r)); N = 4 ** m; chunk = 1 << 20
    for st in range(0, N, chunk):
        e = np.arange(st, min(N, st + chunk)); digs = (e[:, None] >> (2 * np.arange(m))) & 3   # 0 I,1 X,2 Y,3 Z
        ex = ((digs == 1) | (digs == 2)).astype(np.int64); ez = ((digs == 2) | (digs == 3)).astype(np.int64)
        prob = np.prod(p1[digs], 1)
        anti = (ex @ gz.T + ez @ gx.T) % 2                 # symplectic product with each generator
        v = anti @ (1 << np.arange(r + 2 * k))
        np.add.at(P, (v >> r, v & (2 ** r - 1)), prob)
    return P
lam = (0.6, 0.6, 0.6); out = []
for m in range(4, 26, 2):
    k = m // 2; np.random.seed(m); T = stim.Tableau.random(m); code = exact.code_from_tableau(T, k); row = dict(m=m, k=k, r=m - k)
    if m <= 10:
        t0 = time.time(); Pb = brute(*code, lam); row['t_brute'] = time.time() - t0; row['mu_brute'] = exact.metrics(Pb, k)['mu']
    if m + k <= 24:
        t0 = time.time(); Pj = exact.joint_table(*code, lam); mj = exact.metrics(Pj, k)['mu']; row['t_joint'] = time.time() - t0; row['mu_joint'] = mj
    c = smallr.make(smallr.from_stim_tableau(T, k)); L = c.letters(64, 0) if 4 ** k > 64 else c.all_letters(); t0 = time.time()
    c.prepare(L); mu = c.mu(lam)[0]; dt = time.time() - t0
    row['t_smallr_per_letter'] = dt / len(L); row['t_smallr_all_letters_est'] = dt / len(L) * 4 ** k; row['mu_smallr'] = mu
    if 4 ** k <= 64: row['mu_smallr_exact_letters'] = True
    out.append(row); print(row, flush=True)
json.dump(out, open('bench_exact.json', 'w'), indent=1)
