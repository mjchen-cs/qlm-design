import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Clifford-deformed small BB codes under strong dephasing bias (exact): Hadamard on a qubit subset swaps X<->Z there."""
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/certify'); sys.path.insert(0, f'{REPO}/design')
import numpy as np
from smallr import make
from family_exact import codes
from common import threshold_noise
def hadamard(tup, mask):
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup; mask = np.asarray(mask, bool)
    def sw(a, b):
        a2, b2 = a.copy(), b.copy(); a2[:, mask], b2[:, mask] = b[:, mask], a[:, mask]; return a2, b2
    return sw(sx, sz), sw(lxx, lxz), sw(lzx, lzz)
def ysw(tup, mask):
    """S-type deformation X->Y on mask: x stays, z ^= x"""
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup; mask = np.asarray(mask, bool)
    def f(a, b):
        b2 = b.copy(); b2[:, mask] ^= a[:, mask]; return a, b2
    return f(sx, sz), f(lxx, lxz), f(lzx, lzz)
if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for name in ['BB[[18,4]]', 'BB[[18,8]]', 'BB[[24,8]]', 'BB[[30,8]]']:
        tup = codes[name]; m = tup[0][0].shape[1]
        variants = {'plain': tup, 'H on block2': hadamard(tup, np.arange(m) >= m // 2)}
        for s in range(3): variants['H random half %d' % s] = hadamard(tup, rng.random(m) < 0.5)
        for s in range(2): variants['random local Clifford %d' % s] = ysw(hadamard(tup, rng.random(m) < 0.5), rng.random(m) < 0.5)
        for vn, t in variants.items():
            c = make(t); c.prepare(c.letters(20, 0)); th = threshold_noise(c, ('bias', 0.95), it=10)
            print(name, vn, 't* = %.3f' % th, ' mu(0.3,0.3,0.95) = %.3f' % c.mu((0.3, 0.3, 0.95))[0], flush=True)
