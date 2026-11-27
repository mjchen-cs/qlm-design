import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, json; sys.path.insert(0, f'{REPO}/hwgross'); sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify')
import numpy as np, stim
from hw_gross import *
o = json.load(open(f'{REPO}/certify/opt_deform.json'))
devs = {'Wukong180 (T2*)': 0.123, 'Quafu ScQ-P21': 0.125, 'Quafu Baihua': 0.395, 'ibm_kingston': 0.557, 'ibm_fez': 0.728, 'Google rainbow': 1.075}
cs = {'BB[[24,8]] plain': codes['BB[[24,8]]'], 'BB[[24,8]] + optimised layer': apply(codes['BB[[24,8]]'], o['BB[[24,8]]']['choice'])}
np.random.seed(100); cs['random [[24,8]]'] = from_stim_tableau(stim.Tableau.random(24), 8)
out = {}
for name, tup in cs.items():
    c = make(tup); c.prepare(c.letters(200, 12345))
    out[name] = {d: g_exact(c, r) for d, r in devs.items()}; print(name, {d: round(v, 3) for d, v in out[name].items()}, flush=True)
out['limit'] = {d: x_lim(r) / x_bell(r) for d, r in devs.items()}; print('limit', {d: round(v, 3) for d, v in out['limit'].items()})
json.dump(out, open('hw_devices.json', 'w'), indent=1)
