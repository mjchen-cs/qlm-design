import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Threshold vs encoding-circuit depth for three connectivities (and dense reference)."""
import json, time
from common import *
rng = np.random.default_rng(7); out = []
for noise, R in [(('depol',), 0.5), (('bias', 0.95), 0.25)]:
    for m in ((16, 24, 32) if noise[0] == 'depol' else (16, 24)):
        k = int(round(R * m)); data = data_positions(m, k)
        ref = [threshold_noise(prep(code_from_positions(stim.Tableau.random(m), data), noise, seed=s), noise) for s in range(3)]
        out.append(dict(noise=list(noise), m=m, k=k, conn="dense", d=None, t=ref)); print(f"{noise} m={m} dense: {np.round(ref,4)}", flush=True)
        for conn, fn, ds in [("all-to-all", alltoall_tableau, (2, 4, 6, 8, 10, 12)),
                             ("2D grid", grid_tableau, (2, 4, 6, 8, 12, 16)),
                             ("1D chain", brickwork_tableau, (4, 8, 12, 16, 24, 32))]:
            for d in ds:
                ts = [threshold_noise(prep(code_from_positions(fn(m, d, rng), data), noise, seed=s), noise) for s in range(3)]
                out.append(dict(noise=list(noise), m=m, k=k, conn=conn, d=d, t=ts)); json.dump(out, open("depth.json", "w"))
                print(f"{noise} m={m} {conn} d={d}: {np.round(ts,4)}", flush=True)
