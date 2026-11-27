import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("compare_circuit.json"))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
mk = {(12, 6): ("o", "R=1/2 [[12,6]]"), (12, 4): ("s", "R=1/3 [[12,4]]"), (14, 4): ("^", "R=2/7 [[14,4]]")}
ce = {0.001: "#2ca02c", 0.003: "#ff7f0e", 0.01: "#d62728"}
for x in r:
    ax[0].plot(x["mu_circuit"], x["mu_pheno"], mk[(x["m"], x["k"])][0], c=ce[x["e"]], ms=4, mfc="none")
lim = [0.25, 0.95]; ax[0].plot(lim, lim, "k:", lw=1); ax[0].set_xlim(*lim); ax[0].set_ylim(*lim)
ax[0].set_xlabel("$\\mu$, exact circuit-level"); ax[0].set_ylabel("$\\mu$, phenomenological model")
for k_, (s, l) in mk.items(): ax[0].plot([], [], s, c="gray", mfc="none", label=l)
for e, c in ce.items(): ax[0].plot([], [], "o", c=c, label=f"e = {e}")
ax[0].legend(fontsize=7); ax[0].set_title("$\\mathbf{a}$  per-logical factor (144 settings)", fontsize=9, loc="left")
for i, (k_, (s, l)) in enumerate(mk.items()):
    for j, e in enumerate(ce):
        v = [x["c_eff"] for x in r if (x["m"], x["k"]) == k_ and x["e"] == e and x["c_eff"] == x["c_eff"]]
        ax[1].plot(np.full(len(v), i + (j - 1) * 0.2), v, s, c=ce[e], mfc="none", ms=4)
ax[1].axhline(1, c="k", lw=.8); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([l for _, l in mk.values()], fontsize=8)
ax[1].set_ylabel("equivalent gate-error factor $c$ (pheno $e\\to ce$)"); ax[1].set_title("$\\mathbf{b}$  $c<1$: model conservative", fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("fig_circuit.pdf"); plt.savefig("fig_circuit.png", dpi=150)
