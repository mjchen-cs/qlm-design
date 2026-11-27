import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Best threshold of dense random codes vs block length m (optimized over rate), several noise models."""
import json, sys, time
from common import *
which = sys.argv[1]
noises = [('depol',)] if which == 'depol' else [('bias', 0.98), ('bias', 0.95), ('bias', 0.90)]
ms = [8, 12, 16, 20, 24, 28, 32, 36, 40] if which == 'depol' else [8, 12, 16, 20, 24, 28]
Rs = [0.25, 0.375, 0.5, 0.625, 0.75] if which == 'depol' else [0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
rmax = 20 if which == 'depol' else 18
out = []; fn = f"blocksize_{which}.json"
for noise in noises:
    for m in ms:
        for R in Rs:
            k = max(1, int(round(R * m))); r = m - k
            if r > rmax or r < 1: continue
            ts = []
            for s in range(3):
                c = prep(from_stim_tableau(stim.Tableau.random(m), k), noise, seed=s); ts.append(threshold_noise(c, noise))
            out.append(dict(noise=list(noise), m=m, k=k, R=k/m, t=ts)); json.dump(out, open(fn, "w"))
            print(f"{noise} m={m} k={k} R={k/m:.2f}: {np.round(ts,4)}", flush=True)
