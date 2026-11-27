import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
OUT = f'{REPO}/experiment'
P = json.load(open(f'{OUT}/design_prediction.json'))['pred']
M = {('des9','dz100'):([.3925,.0642,.1252],[.0043,.0025,.0035]),('des9','zh50'):([.1334,.0118,.0844],[.0047,.0016,.0034]),
     ('xzalt9','dz100'):([.3569,.0649,.1202],[.0042,.0027,.0034]),('xzalt9','zh50'):([.1234,.0074,.0795],[.0044,.0014,.0035]),
     ('xzzx9','dz100'):([.3402,.0529,.1059],[.0044,.0024,.0034]),('xzzx9','zh50'):([.0834,.0070,.0565],[.0040,.0013,.0028])}
def mu(g, e=None):
    g = np.array(g); m = np.prod(g) ** .25
    return (m, m * .25 * np.sqrt(np.sum((np.array(e) / g) ** 2))) if e is not None else m
NAME = {'css9': 'CSS', 'xzzx9': 'XZZX', 'xzalt9': "XZZX$'$", 'des9': 'designed'}
COL = {'xzzx9': '#9aa6b2', 'xzalt9': '#f2a600', 'des9': '#f47230'}
LAY = {'css9': [], 'xzzx9': [1, 3, 5, 7], 'xzalt9': [2, 3, 7, 8], 'des9': [1, 2, 3, 6, 7, 8]}   # data-qubit index (row-major 3x3) with H
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999'})
fig = plt.figure(figsize=(7.4, 5.3)); G0 = fig.add_gridspec(2, 1, height_ratios=[1, 0.78], hspace=0.62); gs = G0[0].subgridspec(1, 3, width_ratios=[0.8, 1.25, 1.1], wspace=0.42)
# (a) layer schematics
ga = gs[0].subgridspec(2, 2, hspace=0.05, wspace=0.08)
for n, k in enumerate(['css9', 'xzzx9', 'xzalt9', 'des9']):
    a = fig.add_subplot(ga[n // 2, n % 2]); a.set_aspect('equal'); a.axis('off')
    for r in range(2):
        for c in range(2): a.add_patch(Rectangle((c, -r - 1), 1, 1, fc='#f6f6f6' if (r + c) % 2 else '#e9e9e9', ec='#bbb', lw=0.6))
    for i in range(9):
        r, c = divmod(i, 3); h = i in LAY[k]
        a.add_patch(Circle((c, -r), 0.2, fc=(COL.get(k, '#257de0') if h else 'white'), ec='#444', lw=0.8, zorder=3))
        if i in (6, 7): a.add_patch(Circle((c, -r), 0.31, fc='none', ec='#c51b7d', lw=1.1, zorder=4))
    a.add_patch(Circle((-0.75, -1), 0.2, fc='#eeeeee', ec='#444', lw=0.8, zorder=3)); a.text(-0.75, -1, 's', ha='center', va='center', fontsize=6, zorder=5)
    a.add_patch(Circle((-0.75, -1), 0.31, fc='none', ec='#c51b7d', lw=1.1, zorder=4))
    a.set_xlim(-1.15, 2.35); a.set_ylim(-2.35, 0.35); a.set_title(NAME[k], fontsize=7.5, pad=2, color='#222')
fig.text(0.17, 0.455, 'filled: Hadamard in the layer; s: system qubit\nmagenta ring: readout error > 20%', fontsize=6.0, color='#555', ha='center')
# (b) mu measured vs model
b = fig.add_subplot(gs[1]); K = ['xzzx9', 'xzalt9', 'des9']; x0 = {'dz100': 0, 'zh50': 1.25}; w = 0.18
for c in ('dz100', 'zh50'):
    for j, k in enumerate(K):
        m, s = mu(*M[(k, c)]); x = x0[c] + (j - 1) * 0.36
        b.bar(x - w / 2 - 0.005, m, w, color=COL[k], yerr=s, error_kw=dict(elinewidth=1, ecolor='#333'))
        b.bar(x + w / 2 + 0.005, mu(P[k][c]), w, color=COL[k], alpha=0.35, hatch='////', edgecolor='white', lw=0)
b.set_xticks([0, 1.25]); b.set_xticklabels(['native noise', 'injected\n$(0.5,0.5,0.95)$'])
b.set_ylabel('learning factor $\\mu$'); b.set_title('measured (solid) vs predicted (hatched)', fontsize=8)
from matplotlib.patches import Patch
b.legend(handles=[Patch(color=COL[k], label=NAME[k]) for k in K], frameon=False, fontsize=6.8, loc='upper right')
r = mu(*M[('des9', 'zh50')])[0] / mu(*M[('xzzx9', 'zh50')])[0]
b.annotate(f'×{r:.2f} (5.8$\\sigma$)', xy=(1.25 + 0.36, 0.118), xytext=(1.25 - 0.36, 0.17), fontsize=7, ha='center',
           arrowprops=dict(arrowstyle='->', color='#444', lw=0.8))
b.grid(axis='y', color='#e6e6e6', lw=0.6); b.set_axisbelow(True)
# (c) predicted vs measured gain over XZZX
c_ = fig.add_subplot(gs[2]); MK = {'X': 'o', 'Y': 's', 'Z': '^', 'mu': 'D'}
for k in ('xzalt9', 'des9'):
    for ch in ('dz100', 'zh50'):
        ga_, ea = map(np.array, M[(k, ch)]); gb, eb = map(np.array, M[('xzzx9', ch)])
        for i, l in enumerate('XYZ'):
            y = ga_[i] / gb[i]; ey = y * np.hypot(ea[i] / ga_[i], eb[i] / gb[i]); x = P[k][ch][i] / P['xzzx9'][ch][i]
            c_.errorbar(x, y, yerr=ey, fmt=MK[l], color=COL[k], ms=4.5, mec=COL[k], mew=0.9, elinewidth=0.8, mfc=COL[k] if ch == 'zh50' else 'white', zorder=3)
        ma, sa = mu(ga_, ea); mb, sb = mu(gb, eb); y = ma / mb; ey = y * np.hypot(sa / ma, sb / mb); x = mu(P[k][ch]) / mu(P['xzzx9'][ch])
        c_.errorbar(x, y, yerr=ey, fmt='D', color='#222', ms=4.5, mfc=COL[k] if ch == 'zh50' else 'white', mec='#222', mew=0.8, elinewidth=0.8, zorder=4)
lim = (0.85, 3.4); c_.plot(lim, lim, ':', color='#888', lw=0.8); c_.axhline(1, color='#bbb', lw=0.6); c_.axvline(1, color='#bbb', lw=0.6)
c_.fill_between([1, lim[1]], 1, lim[1], color='#f1f7f1', zorder=0)
c_.text(3.3, 0.9, 'both > 1: prediction\nand hardware agree\non the sign of the gain', fontsize=5.8, color='#557755', ha='right', va='bottom')
c_.set_xscale('log'); c_.set_yscale('log'); c_.set_xlim(lim); c_.set_ylim(0.8, 2.2)
for t in (c_.xaxis, c_.yaxis): t.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f')); t.set_minor_formatter(matplotlib.ticker.NullFormatter())
c_.set_xticks([1, 1.5, 2, 3]); c_.set_yticks([1, 1.5, 2])
c_.set_xlabel('predicted gain over XZZX'); c_.set_ylabel('measured gain over XZZX'); c_.set_title('gain per letter and $\\mu$', fontsize=8)
from matplotlib.lines import Line2D
c_.legend(handles=[Line2D([], [], marker=MK[l], ls='', color='#666', ms=4.5, label=f'$G_{l}$') for l in 'XYZ'] +
          [Line2D([], [], marker='D', ls='', color='#222', mfc='#222', ms=4.5, label='$\\mu$'),
           Line2D([], [], marker='o', ls='', color='#666', mfc='white', mec='#666', ms=4.5, label='native'), Line2D([], [], marker='o', ls='', color='#666', ms=4.5, label='injected')],
          frameon=False, fontsize=6.3, loc='upper left', ncol=2, columnspacing=0.6, handletextpad=0.2)
A = json.load(open(f'{OUT}/ablation.json'))['zh50']
sc = list(A.keys()); short = ['ideal\ncircuit', 'gate errors\nonly', 'idle dephasing\nonly', 'gates + idle,\nperfect readout', '+ calibrated\nreadout', 'defects\nreplaced', 'full model', 'hardware']
r1 = [A[n]['mu']['designed'] / A[n]['mu']['XZZX'] for n in sc]; r2 = [A[n]['mu']["XZZX'"] / A[n]['mu']['XZZX'] for n in sc]; r3 = [A[n]['mu']['designed'] / A[n]['mu']["XZZX'"] for n in sc]
mm = {k: mu(*M[(k, 'zh50')]) for k in ('des9', 'xzalt9', 'xzzx9')}
def rr(a_, b_):
    (ma, sa), (mb, sb) = mm[a_], mm[b_]; r = ma / mb; return r, r * np.hypot(sa / ma, sb / mb)
h1, h2, h3 = rr('des9', 'xzzx9'), rr('xzalt9', 'xzzx9'), rr('des9', 'xzalt9')
d = fig.add_subplot(G0[1]); xs = np.arange(len(sc) + 1); w = 0.26
d.bar(xs[:-1] - w, r1, w, color=COL['des9'], label='designed / XZZX'); d.bar(xs[:-1], r2, w, color=COL['xzalt9'], label="XZZX$'$ / XZZX"); d.bar(xs[:-1] + w, r3, w, color='#8c6bb1', label="designed / XZZX$'$")
d.bar([xs[-1] - w], [h1[0]], w, yerr=[h1[1]], color=COL['des9'], hatch='///', edgecolor='white', error_kw=dict(elinewidth=1, ecolor='#333'))
d.bar([xs[-1]], [h2[0]], w, yerr=[h2[1]], color=COL['xzalt9'], hatch='///', edgecolor='white', error_kw=dict(elinewidth=1, ecolor='#333'))
d.bar([xs[-1] + w], [h3[0]], w, yerr=[h3[1]], color='#8c6bb1', hatch='///', edgecolor='white', error_kw=dict(elinewidth=1, ecolor='#333'))
d.axhline(1, color='#999', lw=0.8); d.axvline(len(sc) - 0.5, color='#bbb', lw=0.6, ls=':')
d.set_xticks(xs); d.set_xticklabels(short, fontsize=6.0); d.set_ylim(0.9, 1.85); d.set_ylabel('ratio of $\\mu$')
d.legend(frameon=False, fontsize=6.5, loc='upper left', ncol=3)
d.set_title('ablation of the gain (exact circuit-level model, injected noise $(0.5,0.5,0.95)$; hatched: measured)', fontsize=8, loc='left')
for lab, ax_x, ax_y in (('a', 0.035, 0.955), ('b', 0.33, 0.955), ('c', 0.665, 0.955), ('d', 0.035, 0.40)): fig.text(ax_x, ax_y, lab, fontweight='bold', fontsize=10)
for ext in ('png', 'pdf'): fig.savefig(f'{OUT}/fig_design.{ext}', dpi=300, bbox_inches='tight')
