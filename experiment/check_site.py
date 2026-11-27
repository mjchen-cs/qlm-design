import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, json; sys.path.insert(0, f'{REPO}/experiment'); sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, stim
from expt_circuits import site_circuits
from expt_analyze import letter_G
from make_site import to_stim
S = site_circuits()
def pp(lam):
    lx, ly, lz = lam; return ((1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4)
for kind in ('bare', 'css9', 'xzzx9'):
    d = S[kind]; c = stim.Circuit(); c.append('R', range(10))
    c += to_stim(d['enc']); c.append('PAULI_CHANNEL_1', d['memory'], pp((0.5, 0.5, 0.95))); c += to_stim(d['dec']); c.append('M', range(10))
    bits = c.compile_sampler(seed=1).sample(2_000_000).astype(np.int64)
    idx = bits @ (1 << (9 - np.arange(10))); P = np.bincount(idx, minlength=1024) / len(idx)
    print(kind, [round(letter_G(P, P, P, d['M'], d['n_syn'], l), 4) for l in 'XYZ'])
