import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/experiment'); sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, stim
from expt_circuits import site_circuits
from make_site import to_stim
S = site_circuits()
def pp(lam):
    lx, ly, lz = lam; return ((1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4)
def tables(d):
    allb = ((np.arange(1024)[:, None] >> (9 - np.arange(10))) & 1); T = (allb @ np.array(d['M']).T) % 2; n = d['n_syn']
    syn = (T[:, :n] @ (1 << np.arange(n))) if n else np.zeros(1024, int); xx, zz = T[:, n], T[:, n + 1]
    return syn, {'X': xx, 'Y': (xx + zz) % 2, 'Z': zz}, 2 ** n
def G_plain(cnt, syn, b, nb):
    q = np.bincount(syn, cnt, nb); A = np.bincount(syn, cnt * (1 - 2 * b), nb); ok = q > 0; N = cnt.sum()
    return float(np.sum(A[ok] ** 2 / q[ok]) / N)
def G_unbiased(cnt, syn, b, nb):
    """sum_s (n_s/N) * (n_s m_s^2 - 1)/(n_s - 1)"""
    q = np.bincount(syn, cnt, nb); A = np.bincount(syn, cnt * (1 - 2 * b), nb); N = cnt.sum(); ok = q > 1
    return float(np.sum((A[ok] ** 2 - q[ok]) / (q[ok] - 1)) / N)
rng = np.random.default_rng(0)
for kind in ('css9', 'xzzx9'):
    d = S[kind]; c = stim.Circuit(); c.append('R', range(10))
    c += to_stim(d['enc']); c.append('PAULI_CHANNEL_1', d['memory'], pp((0.5, 0.5, 0.95))); c += to_stim(d['dec']); c.append('M', range(10))
    bits = c.compile_sampler(seed=1).sample(2_000_000).astype(np.int64); idx = bits @ (1 << (9 - np.arange(10)))
    P = np.bincount(idx, minlength=1024) / len(idx); syn, B, nb = tables(d)
    for l in 'XYZ':
        true = G_plain(P * 1e7, syn, B[l], nb)
        pl, ub = [], []
        for r in range(200):
            cnt = rng.multinomial(53000, P).astype(float); pl.append(G_plain(cnt, syn, B[l], nb)); ub.append(G_unbiased(cnt, syn, B[l], nb))
        print(kind, l, 'true %.4f  plug-in %.4f+-%.4f  unbiased %.4f+-%.4f' % (true, np.mean(pl), np.std(pl), np.mean(ub), np.std(ub)))
