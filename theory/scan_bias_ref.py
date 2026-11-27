import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, time, numpy as np
from smallr import *
from scan_bias import thr, lam
res = []
def xtype_code(H):
    """stabilizers = X-type rows of H (r x m); logicals for the remaining qubits via stim completion"""
    return from_strings(["".join("X" if v else "_" for v in row) for row in H])
for n in (3, 5, 7, 9, 11, 13, 15, 17):          # phase-flip repetition codes [[n,1]]: X_i X_{i+1}
    H = np.zeros((n-1, n), np.uint8)
    for i in range(n-1): H[i, i] = H[i, i+1] = 1
    c = make(xtype_code(H)); c.prepare(c.letters(64))
    a = thr(c); res.append(dict(family="rep", m=n, k=1, a_star=a)); print(f"repetition [[{n},1]]: a* = {a:.4f}", flush=True)
rng = np.random.default_rng(0)
for r in (8, 12, 16):                             # random X-type codes (classical random parity checks on Z errors)
    for R in (0.2, 0.3, 0.4, 0.5, 0.6):
        m = int(round(r/(1-R))); k = m-r
        for s in range(3):
            while True:
                H = rng.integers(0, 2, (r, m)).astype(np.uint8)
                import stim
                try:
                    c = make(xtype_code(H)); break
                except Exception: continue
            c.prepare(c.letters(150, s)); a = thr(c)
            res.append(dict(family="xrand", r=r, m=m, k=k, R=k/m, a_star=a))
            print(f"random X-type r={r} m={m} k={k} R={k/m:.2f}: a* = {a:.4f}", flush=True)
        json.dump(res, open("scan_bias_ref.json", "w"), indent=1)
