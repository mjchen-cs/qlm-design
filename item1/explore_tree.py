import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys; sys.path.insert(0, f'{REPO}/theory'); sys.path.insert(0, f'{REPO}/item1')
import numpy as np, stim
from smallr import *
from brickwork import code_from_positions
from tree import tree_tableau
from explore import mu_and_bound
rng = np.random.default_rng(1)
def run(lam, b, L, k, place, ns=3):
    ex_, bd = [], []
    for s in range(ns):
        T, levels = tree_tableau(b, L, rng); inj = [q for lev in levels for q in lev]   # root first
        if place == "top": data = inj[:k]
        elif place == "bottom": data = inj[-k:]
        else: data = list(rng.choice(inj, k, replace=False))
        c = make(code_from_positions(T, sorted(data))); c.prepare(c.letters(80, s))
        a, bb = mu_and_bound(c, lam); ex_.append(a); bd.append(bb)
    return np.median(ex_), np.median(bd)
for name, lam, k32 in [("depol 0.60", (0.6, 0.6, 0.6), 16), ("bias (0.30,0.30,0.95)", (0.3, 0.3, 0.95), 8)]:
    print(f"\n{name}  (dense random [[32,{k32}]] for comparison):")
    for b, L in [(2, 5), (4, 3)][:1] + [(2, 5)][:0]:
        for place in ("top", "random", "bottom"):
            a, bb = run(lam, b, L, k32, place); print(f"   tree b={b} L={L} m=32, logicals at {place:6s}: exact {a:.4f} | T^2/U {bb:.4f}", flush=True)
