import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, json; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify'); sys.path.insert(0, f'{REPO}/design')
import numpy as np
from smallr import make
from family_exact import codes
from opt_deform_lib import apply
from common import threshold_noise
o = json.load(open('opt_deform.json'))
for name in ['BB[[18,8]]', 'BB[[24,8]]']:
    c = make(apply(codes[name], o[name]['choice']))
    c.prepare(c.letters(200, 12345))          # fresh independent letters
    th = threshold_noise(c, ('bias', 0.95), it=10)
    print(name, 'optimised deformation, 200 fresh letters: t* = %.4f  mu(0.30) = %.4f +- %.4f' % ((th,) + c.mu((0.30, 0.30, 0.95))), flush=True)
