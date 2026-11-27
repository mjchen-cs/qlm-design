import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Conservative finite-size extrapolation, restricted to rates inside the rigorous window (where G ~ T is justified)."""
import json, numpy as np
from finite_size import thr_model
from biased_window import windows
cases = [("depol", None), ("lZ=0.90", 0.90), ("lZ=0.95", 0.95), ("lZ=0.98", 0.98)]
tc = {"depol": 3**-.5, "lZ=0.90": np.sqrt((1-.81)/2), "lZ=0.95": np.sqrt((1-.9025)/2), "lZ=0.98": np.sqrt((1-.9604)/2)}
out = {}
for name, lZ in cases:
    t0 = tc[name] + 0.003
    (lo, hi), _, _ = windows(t0, t0, t0 if name == "depol" else lZ)
    Rs = np.linspace(lo + 0.15*(hi-lo), hi - 0.15*(hi-lo), 8)
    print(f"{name}: window at t_c+0.003 = ({lo:.3f}, {hi:.3f}); rates scanned {Rs.round(3)}", flush=True)
    out[name] = []
    for m in (32, 64, 128, 256, 512, 1024, 2048):
        best = (9, None)
        for R in Rs:
            k = max(2, int(round(R*m)))
            t = thr_model(m, k, lZ, "quenched", name == "depol", lo=0.0, hi=0.95, it=18)
            if t == t and t < best[0]: best = (t, k/m)
        out[name].append((m, best[0], best[1])); print(f"   m={m:5d}  conservative t*={best[0]:.4f} at R={best[1]:.2f}   (threshold {tc[name]:.4f})", flush=True)
json.dump(out, open("extrapolate.json", "w"), indent=1)
