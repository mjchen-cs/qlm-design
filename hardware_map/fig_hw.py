import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Fig. 4: processors on the threshold map (median qubit; Google Willow from published values, see willow.py)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = json.load(open("devices_all.json")); devs = D["devices"]; ratio = D["ratio"]
VC = {"IBM": "#1f77b4", "Google": "#2ca02c", "Quafu": "#d62728"}
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
name = lambda r: r["device"].replace("ibm_", "").replace("ScQ-", "") + ("*" if r["T2_assumed"] else "")
def place(a, pts, labels, colors, fs=6.0, logx=True, logy=False):
    """label points without overlaps: greedy search over candidate offsets in display space, leader lines when moved"""
    fig.canvas.draw(); tr = a.transData; placed = []
    order = np.argsort([-p[1] for p in pts])
    cand = [(4, 3), (4, -9), (-4, 3), (-4, -9), (6, 10), (6, -16), (-6, 10), (-6, -16), (14, 3), (-14, 3), (10, 18), (-10, 18), (10, -24), (-10, -24), (22, 10), (-22, 10)]
    for i in order:
        x, y = tr.transform(pts[i]); w = 3.3 * fs * len(labels[i]) / 6.0 * 0.62 * 1.4; h = fs * 1.4
        for dx, dy in cand:
            ha = 'left' if dx >= 0 else 'right'; x0 = x + dx * 1.4 if dx >= 0 else x + dx * 1.4 - w; y0 = y + dy * 1.4
            box = (x0, y0, x0 + w, y0 + h)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed): break
        placed.append(box)
        far = abs(dx) > 6 or abs(dy) > 10
        a.annotate(labels[i], pts[i], xytext=(dx, dy), textcoords='offset points', fontsize=fs, ha=ha, color=colors[i],
                   arrowprops=dict(arrowstyle='-', lw=0.4, color='#999') if far else None)
# (a) gains over Bell
devs_s = sorted(devs, key=lambda r: (["IBM", "Google", "Quafu"].index(r["vendor"]), -r["tau_lim"] / r["tau_bell"]))
x = np.arange(len(devs_s)); g = lambda r, k: r.get(k, np.nan) / r["tau_bell"] if r.get(k) is not None else np.nan
a = ax[0]
a.bar(x, [g(r, "tau_lim") - 1 for r in devs_s], color="#dddddd", label="theoretical limit", width=0.75)
a.plot(x, [g(r, "tau_ideal") - 1 for r in devs_s], "o", c="k", ms=3.5, label="random code, free encoding")
a.plot(x, [g(r, "tau_d12") - 1 for r in devs_s], "s", c="#ff7f0e", ms=4, label="random code, encoder depth 12")
a.axhline(0, c="k", lw=.6); a.set_xticks(x); a.set_xticklabels([name(r) for r in devs_s], rotation=65, fontsize=7.5, ha='right', rotation_mode='anchor')
for t, r in zip(a.get_xticklabels(), devs_s): t.set_color(VC[r["vendor"]])
a.set_ylabel("storage-time gain over Bell pair, $\\tau/\\tau_{\\rm Bell}-1$"); a.set_yscale("symlog", linthresh=0.1)
a.legend(fontsize=5.8, frameon=False, loc='upper right', bbox_to_anchor=(1.03, 0.46), handletextpad=0.3, labelspacing=0.3); a.set_title("$\\mathbf{a}$  processors (median qubit)", fontsize=8.5, loc="left")
# (b) potential gain vs T2/T1
a = ax[1]; rho = [z["rho"] for z in ratio]
a.plot(rho, [z["lim"] for z in ratio], "-", c="gray", lw=1, label="theoretical limit")
a.plot(rho, [z["code"] for z in ratio], "--", c="k", lw=1, label="random code ($m\\leq24$)")
pts, labs, cols = [], [], []
for r in devs:
    p = (r["T2"] / r["T1"], r["tau_ideal"] / r["tau_bell"]); pts.append(p); labs.append(name(r)); cols.append(VC[r["vendor"]])
    a.plot(*p, "o", c=VC[r["vendor"]], mfc="white" if r["T2_assumed"] else VC[r["vendor"]], ms=4.5, zorder=3)
a.set_xscale("log"); a.set_xlabel("$T_2/T_1$ (median qubit)"); a.set_ylabel("$\\tau/\\tau_{\\rm Bell}$ (free encoding)")
a.legend(fontsize=6.5, frameon=False, loc='upper right'); a.set_title("$\\mathbf{b}$  gain grows with dephasing bias", fontsize=8.5, loc="left")
LB = {'P10': (5, -2), 'P18': (5, -2), 'P21': (5, -2), 'Willow': (4, 6)}
for p, l, c in zip(pts, labs, cols):
    if l in LB: a.annotate(l, p, xytext=LB[l], textcoords='offset points', fontsize=6.3, color=c)
a.annotate('IBM, Google,\nother Quafu', (0.85, 1.19), xytext=(1.1, 1.5), fontsize=6, color='#444', ha='center', arrowprops=dict(arrowstyle='-', lw=0.5, color='#999'))
# (c) break-even gate error
a = ax[2]; pts, labs, cols = [], [], []
for r in devs:
    if r.get("e_star_d12") is None or r["e2q"] != r["e2q"]: continue
    es = r["e_star_d12"] if r["e_star_d12"] == r["e_star_d12"] else 1e-4
    a.plot(r["e2q"], es, "o", c=VC[r["vendor"]], ms=4.5, mfc="white" if r["T2_assumed"] else VC[r["vendor"]], zorder=3)
    pts.append((r["e2q"], es)); labs.append(name(r)); cols.append(VC[r["vendor"]])
lim = [1e-4, 0.1]; a.plot(lim, lim, "k:", lw=0.8); a.fill_between(lim, lim, [1, 1], color="#2ca02c", alpha=.08)
a.text(1.5e-4, 3e-2, "coding pays", color="#2ca02c", fontsize=7.5)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*lim); a.set_ylim(1e-4, 0.1)
a.set_xlabel("median two-qubit gate error"); a.set_ylabel("break-even error $e^*$ (depth 12)")
a.set_title("$\\mathbf{c}$  when does coding pay off?", fontsize=8.5, loc="left")
for v, c in VC.items(): a.plot([], [], "o", c=c, ms=4.5, label=v)
a.legend(fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.86), handletextpad=0.2)
LC = {'kingston': ('IBM', (-5, 6), 'right'), 'Willow': ('Willow', (5, 7), 'left'),
      'weber': ('weber', (5, -3), 'left'), 'rainbow': ('rainbow', (-5, -9), 'right'), 'P21': ('P21', (5, -3), 'left')}
for p, l, c in zip(pts, labs, cols):
    if l in LC:
        t, off, ha = LC[l]; a.annotate(t, p, xytext=off, textcoords='offset points', fontsize=6.3, color=c, ha=ha)
a.text(0.03, 0.0042, 'Quafu', color=VC['Quafu'], fontsize=6.3, ha='center')
fig.tight_layout(w_pad=1.0); plt.savefig("fig_hw.pdf", bbox_inches='tight'); plt.savefig("fig_hw.png", dpi=300, bbox_inches='tight')
