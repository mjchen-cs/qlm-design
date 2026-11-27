import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, json; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/design'); sys.path.insert(0, f'{REPO}/xzzx'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np, stim
from smallr import make, from_stim_tableau
from common import threshold_noise
from surface import rotated, xzzx
def prepc(tup, depol):
    c = make(tup); c.prepare(c.all_letters(), depol_only=depol); return c
out = []
for d in [int(a) for a in sys.argv[1].split(",")]:
    codes = {'CSS surface': rotated(d), 'XZZX surface': xzzx(d)}
    for s in range(int(sys.argv[2])):
        np.random.seed(50 + s); codes['random [[%d,1]] #%d' % (d * d, s)] = from_stim_tableau(stim.Tableau.random(d * d), 1)
    for name, tup in codes.items():
        row = dict(d=d, code=name)
        row['depol'] = threshold_noise(prepc(tup, True), ('depol',), it=11)
        for lz in (0.90, 0.95, 0.99):
            row['bias%.2f' % lz] = threshold_noise(prepc(tup, False), ('bias', lz), it=11)
        out.append(row); print(row, flush=True); json.dump(out, open('thr_surface_' + sys.argv[1] + '.json', 'w'), indent=1)
