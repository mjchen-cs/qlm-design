import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = json.load(open("scan2B_results.json")); A = json.load(open("scan2_results.json"))
th = 3 ** -0.5; bell = 2 ** (-2 / 3)
rs = sorted({x["r"] for x in B}); best = []
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
cm = plt.cm.viridis
print(f"{'r':>3s} {'best m':>6s} {'rate':>5s} {'eta* (median at best m)':>24s} {'min':>7s} {'gap to 1/sqrt3':>15s}")
for i, r in enumerate(rs):
    L = [x for x in B if x["r"] == r]; ms = sorted({x["m"] for x in L})
    med = [np.median([x["eta_star"] for x in L if x["m"] == m]) for m in ms]
    ax[0].plot(ms, med, "o-", c=cm(i / (len(rs) - 1)), label=f"r={r}", ms=4)
    j = int(np.nanargmin(med)); mn = min(x["eta_star"] for x in L)
    best.append((r, ms[j], med[j], mn))
    print(f"{r:3d} {ms[j]:6d} {(ms[j]-r)/ms[j]:5.2f} {med[j]:24.4f} {mn:7.4f} {med[j]-th:15.4f}")
for a in ax[:2]: a.axhline(th, c="gray", ls=":"); a.axhline(bell, c="gray", ls="-.", lw=.8)
ax[0].set_xscale("log"); ax[0].set_ylim(0.57, 0.64); ax[0].set_xlabel("block length m"); ax[0].set_ylabel("achievable threshold $\\eta^*$ ($\\mu_{soft}=1/2$)")
ax[0].legend(fontsize=7, ncol=2); ax[0].set_title("a  random codes, fixed number of stabilizers r", fontsize=9, loc="left")
ax[0].text(150, th + .001, "$1/\\sqrt{3}$", fontsize=8); ax[0].text(150, bell + .001, "Bell", fontsize=8)
r_, m_, e_, mn_ = map(np.array, zip(*best))
ax[1].plot(r_, e_, "o-", c="#d62728", label="random, best m (median)")
lv = {x["name"]: x for x in A}
conc = [x for x in A if x["family"] == "concat2"]
ax[1].plot([x["r"] for x in conc], [x["eta_star"] for x in conc], "s", mfc="none", c="k", label="level-2 concatenated")
ax[1].plot([lv["[[32,20,4]] RM"]["r"]], [lv["[[32,20,4]] RM"]["eta_star"]], "D", c="#9467bd", label="[[32,20,4]]")
ax[1].plot([2], [lv["[[8,6,2]]"]["eta_star"]], "^", c="k", label="[[m,m-2,2]] (best)")
ax[1].set_xlabel("number of stabilizers r"); ax[1].set_ylabel("$\\eta^*$"); ax[1].legend(fontsize=7); ax[1].set_ylim(0.57, 0.65)
ax[1].set_title("b  best threshold vs r", fontsize=9, loc="left")
gap = e_ - th; ok = gap > 0
ax[2].loglog(r_[ok], gap[ok], "o-", c="#d62728")
p = np.polyfit(np.log(r_[ok & (r_ >= 8)]), np.log(gap[ok & (r_ >= 8)]), 1)
rr = np.linspace(6, 30, 50); ax[2].loglog(rr, np.exp(np.polyval(p, np.log(rr))), "--", c="gray", label=f"fit r ≥ 8: gap ∝ r^{p[0]:.2f}")
ax[2].set_xlabel("r"); ax[2].set_ylabel("$\\eta^* - 1/\\sqrt{3}$"); ax[2].legend(fontsize=7)
ax[2].set_title("c  gap to the threshold", fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("scan2_summary.png", dpi=150)
print(f"power-law fit of gap (r>=8): exponent {p[0]:.2f}")
print("\nconcatenated (level 2) vs level 1:")
for x in A: print(f"  {x['name']:28s} m={x['m']:3d} k={x['k']:3d} r={x['r']:2d} eta*={x['eta_star']:.4f}")
