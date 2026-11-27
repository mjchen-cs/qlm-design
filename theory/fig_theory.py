import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from theory_check import mu_inf, Rmax, eta_inf
B = json.load(open("scan2B_results.json")); kap = (1+3*.36)/2
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
Rs = np.linspace(0.08, 0.97, 200)
ax[0].plot(Rs, kap**(1/Rs)/2, "k-", lw=1, label="annealed $\\kappa^{1/R}/2$ (= conjectured max)")
ax[0].plot(Rs, [mu_inf(R, .6) for R in Rs], "k--", lw=1, label="REM incl. freezing")
cols = {12: "#1f77b4", 16: "#2ca02c", 18: "#d62728"}
for r, c in cols.items():
    d = {}
    for x in B:
        if x["r"] == r: d.setdefault(x["m"], []).append(x["mu60"])
    ms = sorted(d); ax[0].plot([(m-r)/m for m in ms], [np.median(d[m]) for m in ms], "o", c=c, ms=4, label=f"exact, random codes r={r}")
ax[0].axhline(.5, c="gray", ls=":"); ax[0].axvline(Rmax(.6), c="gray", lw=.6)
ax[0].text(Rmax(.6)+.01, .62, "freezing\n$R_{max}$", fontsize=7)
ax[0].set_ylim(.40, .66); ax[0].set_xlabel("rate R = k/m"); ax[0].set_ylabel("$\\mu_{soft}$ per logical qubit")
ax[0].set_title("$\\mathbf{a}$  $\\eta$ = 0.60", fontsize=9, loc="left"); ax[0].legend(fontsize=6.5, loc="lower center")
es = np.linspace(3**-.5, 0.66, 200)
Rl = np.log2(1+3*es)-1; Rh = 2*np.log2(1+3*es**2)-np.log2(1+3*es**4)-1
ax[1].fill_between(es, Rl, Rh, color="#d62728", alpha=.25, label="rigorous window (SI Theorem 5)")
ax[1].plot(es, [Rmax(e) for e in es], "k--", lw=1, label="REM freezing $R_{max}(\\eta)$")
ax[1].axvline(2**(-2/3), c="gray", ls="-.", lw=.8); ax[1].text(2**(-2/3)+.002, .2, "bare Bell\nsuffices", fontsize=7)
ax[1].set_xlabel("depolarizing fidelity $\\eta$"); ax[1].set_ylabel("rate R"); ax[1].set_ylim(0, 1)
ax[1].set_title("$\\mathbf{b}$  where random codes provably reach $\\mu>1/2$", fontsize=9, loc="left"); ax[1].legend(fontsize=7, loc="lower right")
Rs2 = np.linspace(0.3, 0.97, 60)
ax[2].plot(Rs2, [eta_inf(R) for R in Rs2], "k-", lw=1, label="REM prediction, $m\\to\\infty$")
d = {}
for x in B:
    if x["r"] in (14, 16, 18): d.setdefault((x["r"], x["m"]), []).append(x["eta_star"])
for r, c in [(14, "#9467bd"), (16, "#2ca02c"), (18, "#d62728")]:
    ks = sorted(m for (rr, m) in d if rr == r and (m-r)/m > .3)
    ax[2].plot([(m-r)/m for m in ks], [np.median(d[(r, m)]) for m in ks], "o-", c=c, ms=4, lw=.8, label=f"exact r={r}")
ax[2].axhline(3**-.5, c="gray", ls=":"); ax[2].set_xlabel("rate R"); ax[2].set_ylabel("threshold $\\eta^*$")
ax[2].set_title("$\\mathbf{c}$  asymptotic vs finite-size thresholds", fontsize=9, loc="left"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("fig_theory.pdf"); plt.savefig("fig_theory.png", dpi=150)
