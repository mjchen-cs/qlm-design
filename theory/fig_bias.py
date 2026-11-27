import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from biased_window import windows
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
# (a) windows on the dephasing family
a = np.linspace(0.02, 0.62, 120)
nw = np.array([windows(x, x, 1.0)[0] for x in a]); ow = np.array([windows(x, x, 1.0)[1] for x in a])
ax[0].fill_between(a, nw[:, 0], nw[:, 1], color="#d62728", alpha=.3, label="truncated second moment (new)")
ok = ow[:, 0] < ow[:, 1]
ax[0].fill_between(a[ok], ow[ok, 0], ow[ok, 1], color="#1f77b4", alpha=.5, label="plain second moment (previous)")
for x, lab in [(0.5, "Bell"), (0.445, "Bell, best frame"), (0.3146, "3-qubit code")]:
    ax[0].axvline(x, c="gray", lw=.7, ls="--"); ax[0].text(x + .005, .9, lab, rotation=90, fontsize=7, va="top")
ax[0].set_xlabel("dephasing parameter a   [noise (a, a, 1)]"); ax[0].set_ylabel("rate R"); ax[0].set_ylim(0, 1); ax[0].set_xlim(0, .62)
ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_title("a  rate window, dephasing family", fontsize=9, loc="left")
# (b) window on the threshold sphere, direction lX=lY=t
t = np.linspace(0.005, 0.705, 141)
nb = np.array([windows(x, x, np.sqrt(max(1 - 2 * x * x, 0)) + 1e-4)[0] for x in t])
ob = np.array([windows(x, x, np.sqrt(max(1 - 2 * x * x, 0)) + 1e-4)[1] for x in t])
ax[1].fill_between(t, nb[:, 0], nb[:, 1], color="#d62728", alpha=.3, label="truncated (new)")
ok = ob[:, 0] < ob[:, 1]; ax[1].fill_between(t[ok], ob[ok, 0], ob[ok, 1], color="#1f77b4", alpha=.5, label="plain (previous)")
ax[1].axvline(3 ** -.5, c="gray", lw=.7, ls=":"); ax[1].text(3 ** -.5 + .005, .05, "depolarizing", fontsize=7)
ax[1].set_xlabel("$\\lambda_X=\\lambda_Y$ on the sphere $\\sum\\lambda^2=1$"); ax[1].set_ylabel("rate R"); ax[1].set_ylim(0, 1)
ax[1].legend(fontsize=7, loc="upper left"); ax[1].set_title("b  window at the threshold, all bias directions", fontsize=9, loc="left")
# (c) thresholds t* for noise (t, t, lZ)
B2 = json.load(open("scan_bias2.json")); B3 = json.load(open("scan_bias3.json")) if os.path.exists("scan_bias3.json") else []
lZs = [1.0, 0.98, 0.95, 0.90]; x = np.arange(len(lZs))
tc = [np.sqrt(max(1 - l * l, 0) / 2) for l in lZs]; bell = [0.5 / np.sqrt(l) for l in lZs]
rep = [np.nanmin([d["t_star"] for d in B2 if d["lZ"] == l and d["family"] == "rep"]) for l in lZs]
def best(r, l, src):
    v = [np.nanmedian(d["t_star"]) if isinstance(d["t_star"], list) else d["t_star"] for d in src if d.get("r") == r and d["lZ"] == l]
    v = [u for u in v if u == u]; return min(v) if v else np.nan
ax[2].plot(x, bell, "s--", c="gray", label="unencoded Bell")
ax[2].plot(x, rep, "^-", c="#1f77b4", label="best repetition code [[n,1]]")
for r, c in [(12, "#ff9896"), (16, "#d62728")]:
    ax[2].plot(x, [best(r, l, [d for d in B2 if d["family"] == "rand"]) for l in lZs], "o-", c=c, label=f"random codes r={r}")
for r, c in [(18, "#8c0000"), (20, "k")]:
    v = [best(r, l, B3) for l in lZs]
    if np.isfinite(v).any(): ax[2].plot(x, v, "o-", c=c, label=f"random codes r={r}")
ax[2].plot(x, tc, "k:", lw=2, label="threshold $\\sum\\lambda^2=1$")
ax[2].set_xticks(x); ax[2].set_xticklabels([f"{l:.2f}" for l in lZs]); ax[2].set_xlabel("bias $\\lambda_Z$ of noise $(t,t,\\lambda_Z)$")
ax[2].set_ylabel("threshold $t^*$ ($\\mu_{soft}=1/2$)"); ax[2].legend(fontsize=6.5); ax[2].set_ylim(0, .55)
ax[2].set_title("c  exact thresholds under biased noise", fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("fig_bias.pdf"); plt.savefig("fig_bias.png", dpi=150)
