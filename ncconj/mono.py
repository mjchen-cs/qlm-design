import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Is K(T, k) monotone in k for a fixed tableau T (promoting stabilizers to logicals)? nondecreasing if kappa>1?"""
import sys; sys.path.insert(0, f'{REPO}/theory')
import numpy as np, stim
from exact_codes import joint_table, metrics, code_from_tableau
rng = np.random.default_rng(1); viol = {True: 0, False: 0}; tot = {True: 0, False: 0}; worst = {True: 0, False: 0}
for trial in range(300):
    m = int(rng.integers(3, 8)); lam = rng.uniform(-1, 1, 3)
    p = np.array([(1+lam[0]+lam[1]+lam[2]), (1+lam[0]-lam[1]-lam[2]), (1-lam[0]+lam[1]-lam[2]), (1-lam[0]-lam[1]+lam[2])]) / 4
    if (p < 0).any(): continue
    kap = (1 + np.sum(lam ** 2)) / 2; np.random.seed(trial); T = stim.Tableau.random(m)
    Ks = [1.0] + [metrics(joint_table(*code_from_tableau(T, k), tuple(lam)), k)['Kn'] * 2 ** k for k in range(1, m + 1)]
    up = kap > 1; d = np.diff(np.log(Ks)) * (1 if up else -1)
    tot[up] += len(d); viol[up] += int((d < -1e-12).sum()); worst[up] = min(worst[up], d.min())
print('kappa>1: steps', tot[True], 'violations of K nondecreasing', viol[True], 'worst', worst[True])
print('kappa<1: steps', tot[False], 'violations of K nonincreasing', viol[False], 'worst', worst[False])
