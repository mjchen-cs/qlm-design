import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.optimize import brentq
from biased_window import windows
plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888', 'axes.labelcolor': '#222'})
C = dict(code='#d6604d', bell='#7a7a7a', thr='#222222', q0='#2c7fb8', rep='#4daf4a', xz='#f47230', css='#257de0')
fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.42)
# (a) protocol schematic
a = fig.add_subplot(gs[0, 0]); a.axis('off'); a.set_xlim(0, 10); a.set_ylim(0, 6)
def box(x, y, w, h, txt, fc):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15', fc=fc, ec='#444', lw=0.8, zorder=3)); a.text(x + w / 2, y + h / 2, '', zorder=4); a.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=7, zorder=5)
a.plot([0.4, 9.6], [5.0, 5.0], color='#444', lw=1)                       # system line
for y in (1.0, 1.7, 2.4, 3.1): a.plot([0.4, 9.6], [y, y], color='#444', lw=1)   # memory lines
a.text(0.2, 5.0, 'system', ha='right', va='center', fontsize=6.5); a.text(0.2, 2.05, 'memory\n$[[m,k]]$', ha='right', va='center', fontsize=6.5)
box(0.9, 0.7, 1.4, 4.6, 'Bell\n+\nencode', '#eeeeee'); box(4.0, 4.55, 1.8, 0.9, r'$\Lambda_P$', '#fde0c5')
for y in (1.0, 1.7, 2.4, 3.1): box(4.4, y - 0.27, 1.0, 0.54, r'$\mathcal{N}_{\lambda}$', '#d1e5f0')
box(7.2, 0.7, 1.5, 4.6, 'decode\n+\nmeasure', '#eeeeee')
a.text(5.0, 3.75, 'memory noise, every qubit', ha='center', fontsize=6, color='#2c7fb8')
a.text(5.0, -0.05, r'letter factors $G_\sigma=\sum_s A_s^2/q_s$;  $\mu=e^{\mathbb{E}\ln G/k}$;  growing advantage iff $\mu>1/2$', ha='center', fontsize=6.3)
a.text(9.65, 5.0, ' $s$, Bell\n parity', va='center', fontsize=6)
a.set_title('$\\mathbf{a}$  learning with a coded noisy memory', loc='left', fontsize=8)
# (b) rigorous window on the threshold sphere for every bias direction
b = fig.add_subplot(gs[0, 1]); t = np.linspace(0.005, 0.705, 141)
nb = np.array([windows(x, x, np.sqrt(max(1 - 2 * x * x, 0)) + 1e-4)[0] for x in t])
b.fill_between(t, nb[:, 0], nb[:, 1], color=C['code'], alpha=0.35, lw=0)
b.plot(t, nb[:, 0], color=C['code'], lw=0.8); b.plot(t, nb[:, 1], color=C['code'], lw=0.8)
b.axvline(3 ** -.5, color='#999', lw=0.7, ls=':'); b.text(3 ** -.5 - 0.01, 0.93, 'depolarizing', ha='right', fontsize=6.3, color='#555')
b.text(0.45, 0.40, 'random codes reach\n$\\mu=\\kappa^{1/R}/2$', ha='center', fontsize=6.8, color='#8c2d04')
b.set_xlabel(r'$\lambda_X=\lambda_Y$ on the threshold sphere $\sum\lambda^2=1$'); b.set_ylabel('code rate $R$'); b.set_ylim(0, 1); b.set_xlim(0, 0.72)
b.set_title('$\\mathbf{b}$  provable rate window at the threshold', loc='left', fontsize=8)
# (c) biased noise (t,t,lZ): thresholds, zero-capacity region, codes
c = fig.add_subplot(gs[1, 0]); lz = np.linspace(0.88, 1.0, 200)
tc = np.sqrt((1 - lz ** 2) / 2)
def lhs(t, l):
    px = (1 - l) / 4; pz = (1 - 2 * t + l) / 4; return 2 * px + pz + px + 2 * np.sqrt(px * pz)
tq = np.array([brentq(lambda t: lhs(t, l) - 0.5, 0, (1 + l) / 2 - 1e-9) if l < 1 else 0.0 for l in lz])
c.fill_between(lz, tc, tq, color=C['q0'], alpha=0.13, lw=0); c.annotate('advantage possible,\nbut quantum capacity $Q=0$', xy=(0.925, 0.31), xytext=(0.94, 0.06), fontsize=6, color=C['q0'], arrowprops=dict(arrowstyle='->', color=C['q0'], lw=0.7))
c.plot(lz, tc, color=C['thr'], lw=1.6, label=r'threshold $\sum\lambda^2=1$')
c.plot(lz, tq, color=C['q0'], lw=1, ls='--', label='$Q=0$ boundary (cloning)')
c.plot(lz, 0.5 / np.sqrt(lz), color=C['bell'], lw=1, label='unencoded Bell pair')
B2 = json.load(open('scan_bias2.json')); B3 = json.load(open('scan_bias3.json')); L = [1.0, 0.98, 0.95, 0.90]
rep = [np.nanmin([d['t_star'] for d in B2 if d['lZ'] == l and d['family'] == 'rep']) for l in L]
def best(r, l, src):
    v = [np.nanmedian(d['t_star']) if isinstance(d['t_star'], list) else d['t_star'] for d in src if d.get('r') == r and d['lZ'] == l]
    v = [u for u in v if u == u]; return min(v) if v else np.nan
r18 = [best(18, l, B3) for l in L]; r18[0] = 0.183
c.plot(L, rep, '^-', color=C['rep'], ms=4, lw=0.9, label='best repetition code')
c.plot([0.90, 0.95, 0.99], [0.669, 0.669, 0.673], 's-', color=C['css'], ms=3.5, lw=0.9, label='CSS surface $d=5$')
c.plot([0.90, 0.95, 0.99], [0.527, 0.394, 0.273], 'D-', color=C['xz'], ms=3.5, lw=0.9, label='XZZX surface $d=5$')
c.plot(L, r18, 'o-', color=C['code'], ms=4, lw=1.1, label='random codes ($r=18$)')
c.set_xlim(1.002, 0.885); c.set_ylim(0, 1.06); c.set_xlabel(r'bias $\lambda_Z$ of memory noise $(t,t,\lambda_Z)$'); c.set_ylabel(r'learning threshold $t^*$ (lower is better)')
c.legend(fontsize=5.6, frameon=False, loc='upper left', ncol=2, columnspacing=0.8)
c.set_title('$\\mathbf{c}$  biased noise: codes and the zero-capacity region', loc='left', fontsize=8)
# (d) depolarizing: finite blocks approach the threshold
d = fig.add_subplot(gs[1, 1]); m = [8, 12, 16, 20, 24, 28, 32, 36, 40]; eta = [0.6024, 0.5972, 0.5852, 0.5835, 0.5808, 0.5789, 0.5788, 0.5780, 0.5778]
d.axhspan(3 ** -.5, 2 / 3, color=C['q0'], alpha=0.10, lw=0)
d.axhline(2 / 3, color=C['q0'], ls='--', lw=1); d.text(41, 2 / 3 - 0.004, '$Q=0$ for $\\eta\\leq2/3$', ha='right', va='top', fontsize=6, color=C['q0'])
d.axhline(2 ** (-2 / 3), color=C['bell'], lw=1); d.text(41, 2 ** (-2 / 3) + 0.002, 'unencoded Bell pair', ha='right', fontsize=6, color='#555')
d.axhline(3 ** -.5, color=C['thr'], lw=1.6); d.text(7, 3 ** -.5 + 0.0015, r'threshold $1/\sqrt{3}$', ha='left', fontsize=6)
d.plot(m, eta, 'o-', color=C['code'], ms=4, lw=1.1, label='dense random blocks (exact, best rate)')
d.set_xlabel('block length $m$'); d.set_ylabel(r'depolarizing threshold $\eta^*$'); d.set_ylim(0.57, 0.68); d.set_xlim(6, 42)
d.legend(fontsize=6, frameon=False, loc='center right'); d.set_title('$\\mathbf{d}$  depolarizing memory: convergence with $m$', loc='left', fontsize=8)
for ext in ('pdf', 'png'): fig.savefig(f'{REPO}/theory/fig1_theory.{ext}', dpi=300, bbox_inches='tight')
print('r18', r18, 'rep', rep)
