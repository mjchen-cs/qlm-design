import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Design rules: (1) best threshold vs block size (exact + conservative finite-size model), minimal block size table;
(2) threshold vs encoding depth for three connectivities, depth needed to come within delta of the dense value."""
import sys, json, os, numpy as np, matplotlib
sys.path.insert(0, f'{REPO}/theory')
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from finite_size import thr_model
from biased_window import windows
NO = {"depol": ('depol',), "0.98": ('bias', 0.98), "0.95": ('bias', 0.95), "0.90": ('bias', 0.90)}
TC = {"depol": 3 ** -.5, "0.98": np.sqrt((1 - .98 ** 2) / 2), "0.95": np.sqrt((1 - .95 ** 2) / 2), "0.90": np.sqrt((1 - .9 ** 2) / 2)}
COL = {"depol": "#444444", "0.90": "#1f77b4", "0.95": "#d62728", "0.98": "#9467bd"}
LAB = {"depol": "depolarizing $\\eta$", "0.90": "$(t,t,0.90)$", "0.95": "$(t,t,0.95)$", "0.98": "$(t,t,0.98)$"}
def key(n): return "depol" if n[0] == 'depol' else f"{n[1]:.2f}"
data = []
for f in ("blocksize_depol.json", "blocksize_bias.json"):
    if os.path.exists(f): data += json.load(open(f))
best = {}
for x in data:
    kk = key(x["noise"]); v = np.nanmedian(x["t"])
    if kk != "depol" and x["m"] > 24: continue      # r <= 18 forces R >= 0.36 here: rate-constrained, not representative
    if v == v and (x["m"] not in best.setdefault(kk, {}) or v < best[kk][x["m"]][0]): best[kk][x["m"]] = (v, x["R"])
# conservative model at larger m, rates restricted to the interior of the window
model = {}
for kk in NO:
    t0 = TC[kk] + 0.003; lZ = None if kk == "depol" else float(kk)
    (lo, hi), _, _ = windows(t0, t0, t0 if kk == "depol" else lZ)
    Rs = np.linspace(lo + .15 * (hi - lo), hi - .15 * (hi - lo), 8); model[kk] = {}
    for m in (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512):
        v = min((thr_model(m, max(2, int(round(R * m))), lZ, "quenched", kk == "depol", 0.0, 0.95, 18) for R in Rs), key=lambda z: z if z == z else 9)
        model[kk][m] = v
# minimal block size table
def m_min(kk, x):
    ex = [m for m, (v, R) in sorted(best.get(kk, {}).items()) if v < x]
    if ex: return f"{ex[0]}", "exact"
    mo = [m for m, v in sorted(model[kk].items()) if v < x]
    return (f"~{mo[0]}" if mo else ">512"), "model"
rows = []
print("best exact threshold vs m:")
for kk in NO:
    if kk in best: print(" ", kk, {m: round(v, 4) for m, (v, R) in sorted(best[kk].items())})
print("\nminimal block size m to get a growing advantage at noise level x (exact where available, else conservative model):")
targets = {"depol": [0.60, 0.59, 0.585, 0.58, 0.579, 0.578], "0.90": [0.36, 0.34, 0.33, 0.32, 0.315, 0.31],
           "0.95": [0.30, 0.28, 0.26, 0.24, 0.23, 0.225], "0.98": [0.26, 0.24, 0.22, 0.20, 0.17, 0.15]}
for kk, xs in targets.items():
    line = f"  {kk:6s} (threshold {TC[kk]:.4f}): " + ", ".join(f"x={x}: m={m_min(kk, x)[0]}" for x in xs)
    print(line); rows.append((kk, [(x, *m_min(kk, x)) for x in xs]))
json.dump(dict(best={k: {str(m): v for m, v in d.items()} for k, d in best.items()}, model=model, table=rows), open("design_blocksize_summary.json", "w"), indent=1)
# depth analysis
dep = json.load(open("depth.json")) if os.path.exists("depth.json") else []
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
for kk in NO:
    if kk not in best: continue
    ms = sorted(best[kk]); ax[0].plot(ms, [best[kk][m][0] - TC[kk] for m in ms], "o", c=COL[kk], label=LAB[kk] + " exact")
    mm = sorted(model[kk]); ax[0].plot(mm, [model[kk][m] - TC[kk] for m in mm], "-", c=COL[kk], lw=1, alpha=.7)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("block length m"); ax[0].set_ylabel("best threshold $-$ asymptotic threshold")
ax[0].set_title("a  dense random blocks (lines: conservative model)", fontsize=9, loc="left"); ax[0].legend(fontsize=7); ax[0].set_ylim(1e-5, 0.3)
summary_depth = {}
for i, (kk, m0) in enumerate([("depol", 32), ("0.95", 24)]):
    a = ax[1 + i]; rows_d = [x for x in dep if key(x["noise"]) == kk and x["m"] == m0]
    ref = [x for x in rows_d if x["conn"] == "dense"]
    if ref: a.axhline(np.nanmedian(ref[0]["t"]), c="k", ls="--", lw=1, label="dense random")
    for conn, c in [("all-to-all", "#2ca02c"), ("2D grid", "#ff7f0e"), ("1D chain", "#1f77b4")]:
        rr = sorted([x for x in rows_d if x["conn"] == conn], key=lambda z: z["d"])
        if rr: a.plot([x["d"] for x in rr], [np.nanmedian(x["t"]) for x in rr], "o-", c=c, label=conn)
    a.axhline(TC[kk], c="gray", ls=":", lw=1); a.set_xlabel("encoding depth (layers of 2-qubit Cliffords)")
    a.set_ylabel("threshold" + (" $\\eta^*$" if kk == "depol" else " $t^*$")); a.legend(fontsize=7)
    a.set_title(f"{'bc'[i]}  encoding depth, m={m0}, " + ("depolarizing" if kk == "depol" else "noise $(t,t,0.95)$"), fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("fig_design.pdf"); plt.savefig("fig_design.png", dpi=150)
print("\nencoding depth needed to come within delta of the dense threshold (median over 3 circuits):")
for kk, delta in [("depol", 0.002), ("0.95", 0.01)]:
    for m0 in sorted({x["m"] for x in dep if key(x["noise"]) == kk}):
        rows_d = [x for x in dep if key(x["noise"]) == kk and x["m"] == m0]; ref = [x for x in rows_d if x["conn"] == "dense"]
        if not ref: continue
        tref = np.nanmedian(ref[0]["t"]); line = f"  {kk} m={m0} (dense {tref:.4f}, delta={delta}):"
        for conn in ("all-to-all", "2D grid", "1D chain"):
            rr = sorted([x for x in rows_d if x["conn"] == conn], key=lambda z: z["d"])
            ok = [x["d"] for x in rr if np.nanmedian(x["t"]) <= tref + delta]
            line += f"  {conn}: " + (f"d={ok[0]}" if ok else f">{rr[-1]['d'] if rr else '?'}")
        print(line)
