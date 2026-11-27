import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = json.load(open("devices_all.json")); devs = D["devices"]; ratio = D["ratio"]
VC = {"IBM": "#1f77b4", "Google": "#2ca02c", "Quafu": "#d62728"}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
# (a) gains over Bell
devs_s = sorted(devs, key=lambda r: (r["vendor"], -r["tau_lim"] / r["tau_bell"]))
x = np.arange(len(devs_s))
g = lambda r, k: r.get(k, np.nan) / r["tau_bell"] if r.get(k, None) is not None else np.nan
ax[0].bar(x, [g(r, "tau_lim") - 1 for r in devs_s], color="#dddddd", label="theoretical limit")
ax[0].plot(x, [g(r, "tau_ideal") - 1 for r in devs_s], "o", c="k", ms=4, label="random code, free encoding")
ax[0].plot(x, [g(r, "tau_d12") - 1 for r in devs_s], "s", c="#ff7f0e", ms=5, label="random code, encoding depth 12")
ax[0].axhline(0, c="k", lw=.7)
ax[0].set_xticks(x); ax[0].set_xticklabels([r["device"].replace("ibm_", "") + ("*" if r["T2_assumed"] else "") for r in devs_s], rotation=70, fontsize=7)
for t, r in zip(ax[0].get_xticklabels(), devs_s): t.set_color(VC[r["vendor"]])
ax[0].set_ylabel("storage-time gain over Bell pair, $\\tau/\\tau_{\\rm Bell}-1$"); ax[0].set_yscale("symlog", linthresh=0.1)
ax[0].legend(fontsize=7); ax[0].set_title("a  devices (median qubit)", fontsize=9, loc="left")
# (b) potential gain vs T2/T1
rho = [z["rho"] for z in ratio]
ax[1].plot(rho, [z["lim"] for z in ratio], "-", c="gray", label="theoretical limit")
ax[1].plot(rho, [z["code"] for z in ratio], "--", c="k", label="random code (m$\\leq$24), free encoding")
for r in devs:
    ax[1].plot(r["T2"] / r["T1"], r["tau_ideal"] / r["tau_bell"], "o", c=VC[r["vendor"]], mfc="none" if r["T2_assumed"] else VC[r["vendor"]], ms=6)
    ax[1].annotate(r["device"].replace("ibm_", ""), (r["T2"] / r["T1"], r["tau_ideal"] / r["tau_bell"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].set_xlabel("$T_2/T_1$ (median qubit)"); ax[1].set_ylabel("$\\tau/\\tau_{\\rm Bell}$")
ax[1].legend(fontsize=7); ax[1].set_title("b  potential gain grows with dephasing bias", fontsize=9, loc="left")
# (c) break-even gate error
for r in devs:
    if r.get("e_star_d12") is None or r["e2q"] != r["e2q"]: continue
    es = r["e_star_d12"]
    if es != es: es = 1e-4
    ax[2].plot(r["e2q"], es, "o", c=VC[r["vendor"]], ms=6, mfc="none" if r["T2_assumed"] else VC[r["vendor"]])
    ax[2].annotate(r["device"].replace("ibm_", ""), (r["e2q"], es), fontsize=6, xytext=(3, 2), textcoords="offset points")
lim = [1e-4, 0.1]; ax[2].plot(lim, lim, "k:", lw=1); ax[2].fill_between(lim, lim, [1, 1], color="#2ca02c", alpha=.08)
ax[2].text(3e-4, 2e-2, "coding pays", color="#2ca02c", fontsize=8)
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlim(*lim); ax[2].set_ylim(1e-4, 0.1)
ax[2].set_xlabel("median 2-qubit gate error"); ax[2].set_ylabel("break-even error $e^*$ (encoding depth 12)")
ax[2].set_title("c  when does a coded memory pay off?", fontsize=9, loc="left")
for v, c in VC.items(): ax[2].plot([], [], "o", c=c, label=v)
ax[2].legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig("fig_hw.pdf"); plt.savefig("fig_hw.png", dpi=150)
