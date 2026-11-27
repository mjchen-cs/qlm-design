import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
R = json.load(open("scan_results.json"))
def H(eta):
    p = 3 * (1 - eta) / 4; return -(1 - p) * np.log2(1 - p) - p * np.log2(p / 3)
eta_hash = brentq(lambda e: 1 - H(e), 0.6, 0.9); eta_th = 3 ** -0.5; eta_bell = 2 ** (-2 / 3)
print(f"reference: Renyi-2 threshold 1/sqrt3={eta_th:.4f}, Bell sampling {eta_bell:.4f}, hashing bound eta={eta_hash:.4f}")
print("max theorem violation (should be <= 0):", max(r["bound_violation"] for r in R))
fams = {}
for r in R:
    if r["family"].startswith("rand"): fams.setdefault((r["family"], r["m"]), []).append(r)
rows = []
print(f"\n{'family':9s} {'m':>3s} {'k':>3s} {'n':>3s}  {'eta*_mu med':>11s} {'best':>7s}  {'eta*_K med':>10s} {'best':>7s}  "
      f"{'Pf(.60)':>7s} {'mu(.60)':>7s}  {'Pf(.63)':>7s} {'mu(.63)':>7s}")
for (f, m), L in sorted(fams.items()):
    em = np.array([x["eta_mu"] for x in L]); eK = np.array([x["eta_K"] for x in L])
    g = lambda e, key: np.median([x["grid"][str(e)][key] for x in L])
    rows.append((f, m, L[0]["k"], np.median(em), em.min(), np.median(eK), eK.min()))
    print(f"{f:9s} {m:3d} {L[0]['k']:3d} {len(L):3d}  {np.median(em):11.4f} {em.min():7.4f}  {np.median(eK):10.4f} {eK.min():7.4f}  "
          f"{g(0.6,'Pf'):7.3f} {g(0.6,'mu'):7.3f}  {g(0.63,'Pf'):7.3f} {g(0.63,'mu'):7.3f}")
print("\nstructured codes:")
for r in R:
    if not r["family"].startswith("rand"):
        print(f"  {r['name']:20s} eta*_mu={r['eta_mu']:.4f} eta*_K={r['eta_K']:.4f} Pf(.60)={r['grid']['0.6']['Pf']:.3f} mu(.60)={r['grid']['0.6']['mu']:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
cols = {"rand0.25": "#1f77b4", "rand0.5": "#d62728", "rand0.75": "#2ca02c"}
for f in cols:
    rr = [x for x in rows if x[0] == f]
    if not rr: continue
    ms = [x[1] for x in rr]
    ax[0].plot(ms, [x[3] for x in rr], "o-", c=cols[f], label=f"random, R={f[4:]}: $\\mu_{{soft}}=1/2$ (median)")
    ax[0].plot(ms, [x[5] for x in rr], "s--", c=cols[f], mfc="none", label=f"random, R={f[4:]}: $K=1$ (median)")
c2 = [r for r in R if r["family"] == "C2"]
ax[0].plot([r["m"] for r in c2], [r["eta_mu"] for r in c2], "^-", c="k", label="[[m,m-2,2]]: $\\mu_{soft}=1/2$")
ax[0].plot([r["m"] for r in c2], [r["eta_K"] for r in c2], "v--", c="k", mfc="none", label="[[m,m-2,2]]: $K=1$")
ax[0].axhline(eta_th, c="gray", ls=":"); ax[0].text(16.3, eta_th, "$1/\\sqrt{3}$", va="center")
ax[0].axhline(eta_bell, c="gray", ls="-.", lw=.8); ax[0].text(16.3, eta_bell, "Bell", va="center")
ax[0].set_xlabel("block length m"); ax[0].set_ylabel("threshold fidelity $\\eta^*$"); ax[0].legend(fontsize=6.5); ax[0].set_xlim(3, 18)
ax[0].set_title("a  thresholds vs block length (exact)", fontsize=9, loc="left")
L = [x for x in R if x["family"] == "rand0.5"]
for m in sorted({x["m"] for x in L}):
    xs = [x for x in L if x["m"] == m]
    pf = [np.median([x["grid"][str(e)]["Pf"] for x in xs]) for e in [0.58, 0.6, 0.63, 0.66, 0.7, 0.75]]
    mu = [np.median([x["grid"][str(e)]["mu"] for x in xs]) for e in [0.58, 0.6, 0.63, 0.66, 0.7, 0.75]]
    ax[1].plot(pf, mu, "o-", label=f"m={m}", alpha=.4 + .6 * m / 16, c="#d62728")
ax[1].axhline(0.5, c="gray", ls=":"); ax[1].set_xlabel("coset-MLD block failure $P_{fail}$"); ax[1].set_ylabel("$\\mu_{soft}$ per logical qubit")
ax[1].set_title("b  random R=1/2 codes, $\\eta$=0.58...0.75", fontsize=9, loc="left"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("scan_summary.png", dpi=150)
