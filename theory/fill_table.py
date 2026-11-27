import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, os, numpy as np
B2 = json.load(open("scan_bias2.json")); B3 = json.load(open("scan_bias3.json")); B1 = json.load(open("scan_bias.json"))
lZs = [1.0, 0.98, 0.95, 0.90]
def best(rows):
    by = {}
    for d in rows:
        v = d["t_star"] if isinstance(d["t_star"], list) else [d["t_star"]]
        by.setdefault(round(d["R"], 3), []).extend(v)
    med = {R: np.nanmedian(v) for R, v in by.items()}
    R = min(med, key=med.get); return med[R], R
out = {}
for r in (12, 16, 18, 20):
    row = []
    for l in lZs:
        src = [d for d in B2 if d["family"] == "rand" and d["r"] == r and d["lZ"] == l] + [d for d in B3 if d["r"] == r and d["lZ"] == l]
        if r == 18 and l == 1.0: src = [dict(R=d["R"], t_star=d["a_star"]) for d in B1 if d["r"] == 18]
        row.append(best(src) if src else (np.nan, None))
    out[r] = row; print(f"r={r}: " + "  ".join(f"{v:.3f} (R={R})" if R else "  -  " for v, R in row))
json.dump({str(k): [[float(v), R] for v, R in row] for k, row in out.items()}, open("bias_table.json", "w"))
