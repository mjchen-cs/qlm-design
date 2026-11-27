import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Check K(code) <= max(1, kappa)^m over random stabilizer codes (code state Pi_C/2^k), exact."""
import sys; sys.path.insert(0, f'{REPO}/theory')
import numpy as np, stim
from exact_codes import joint_table, metrics, code_from_tableau
rng = np.random.default_rng(0); worst = -9
for trial in range(400):
    m = int(rng.integers(2, 9)); k = int(rng.integers(0, m + 1))
    lam = rng.uniform(-1, 1, 3)
    p = np.array([(1+lam[0]+lam[1]+lam[2]), (1+lam[0]-lam[1]-lam[2]), (1-lam[0]+lam[1]-lam[2]), (1-lam[0]-lam[1]+lam[2])]) / 4
    if (p < 0).any(): continue
    np.random.seed(trial); T = stim.Tableau.random(m)
    if k == 0: K = 1.0
    else:
        d = metrics(joint_table(*code_from_tableau(T, k), tuple(lam)), k); K = d['Kn'] * 2 ** k
    kap = (1 + np.sum(lam ** 2)) / 2; ratio = np.log(K) / (m * np.log(max(1, kap))) if kap > 1 else np.log(K)
    worst = max(worst, np.log(K) - m * np.log(max(1, kap)))
print('max over trials of ln K - m ln max(1,kappa) =', worst)
