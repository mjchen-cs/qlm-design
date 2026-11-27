import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Baseline: estimate the letter factor G by sampling (what a direct Monte Carlo of the protocol does).
Samples N errors, records (syndrome, letter bit), unbiased estimator sum_s (n_s/N)(n_s m_s^2 - 1)/(n_s - 1).
Reports samples needed for 10% relative accuracy of G vs code size (random [[m, m/2]], depolarizing 0.6)."""
import sys, json; sys.path.insert(0, f'{REPO}/learnmem_pkg')
import numpy as np, stim
from learnmem import smallr
lam = (0.6, 0.6, 0.6); rng = np.random.default_rng(0); out = []
p1 = np.array([(1 + 3 * 0.6) / 4] + [(1 - 0.6) / 4] * 3)
for m in (8, 12, 16, 20, 24, 28):
    k = m // 2; np.random.seed(2000 + m); tup = smallr.from_stim_tableau(stim.Tableau.random(m), k)
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup; c = smallr.make(tup)
    b = rng.integers(0, 2, k); cc = rng.integers(0, 2, k); b[0] = 1                    # one random letter
    ox, oz = (b @ lxx + cc @ lzx) % 2, (b @ lxz + cc @ lzz) % 2
    c.prepare([(smallr.pack(ox)[0], smallr.pack(oz)[0])]); Gtrue = float(np.exp(c.logG(lam)[0]))
    def sample(N):
        d = rng.choice(4, size=(N, m), p=p1); ex = ((d == 1) | (d == 2)).astype(np.int64); ez = ((d == 2) | (d == 3)).astype(np.int64)
        syn = ((ex @ sz.T + ez @ sx.T) % 2) @ (1 << np.arange(m - k)); bit = (ex @ oz + ez @ ox) % 2
        return syn, bit
    def G_est(syn, bit):
        u, inv = np.unique(syn, return_inverse=True); n = np.bincount(inv); A = np.bincount(inv, 1 - 2 * bit.astype(float)); ok = n > 1
        return float(np.sum((A[ok] ** 2 - n[ok]) / (n[ok] - 1)) / len(syn))
    N = 20000; ests = [G_est(*sample(N)) for _ in range(30)]; sd = np.std(ests)
    Nreq = N * (sd / (0.1 * Gtrue)) ** 2
    row = dict(m=m, k=k, r=m - k, G_true=Gtrue, mean_est=float(np.mean(ests)), sd_at_20000=float(sd), N_for_10pct=float(Nreq))
    out.append(row); print(row, flush=True)
json.dump(out, open('bench_sampling.json', 'w'), indent=1)
