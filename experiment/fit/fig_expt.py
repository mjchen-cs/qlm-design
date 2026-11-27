import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = json.load(open('model_vs_data.json')); res = R['results']
C = {'bare': ('#7a7a7a', 'o', 'Bell pair (no code)'), 'css9': ('#257de0', 's', 'CSS [[9,1]]'), 'xzzx9': ('#f47230', '^', 'XZZX [[9,1]]')}
T = [0.40, 0.50, 0.60]; codes = ['zh40', 'zh50', 'zh60']; XN = 0.27          # x position of the native (dz100) fit point
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'axes.labelcolor': '#222'})
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.45), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.1, 1.0]))
YMIN = 2e-4
def point(a, x, d, e, col, m, fill=True):
    if d - 2 * e <= 0:                                                    # consistent with zero -> 2 sigma upper limit
        ul = d + 2 * e if d > 0 else 2 * e
        a.plot([x - 0.012, x + 0.012], [ul, ul], color=col, lw=1.3, zorder=3)
        a.annotate('', xy=(x, ul / 2.6), xytext=(x, ul), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.1, mutation_scale=7), zorder=3)
    else:
        a.errorbar([x], [d], yerr=[e], fmt=m, color=col, ms=5, mec='white', mew=0.8, elinewidth=1, capsize=0, zorder=3,
                   mfc=col if fill else 'white')
for i, l in enumerate('XYZ'):
    a = ax[i]
    a.axvspan(XN - 0.05, XN + 0.05, color='#f3f3f3', zorder=0, lw=0)
    for k, (col, m, lab) in C.items():
        f = [res[f'{k}_{c}']['fit'][i] for c in codes]; ide = [res[f'{k}_{c}']['ideal'][i] for c in codes]
        a.plot(T, f, '-', color=col, lw=1.5, alpha=0.85)
        a.plot(T, ide, ':', color=col, lw=1.2, alpha=0.7)
        for x, c in zip(T, codes): point(a, x, res[f'{k}_{c}']['data'][i], res[f'{k}_{c}']['err'][i], col, m)
        # native noise (dz100): the fit point (model as short bar, data as marker)
        fn = res[f'{k}_dz100']['fit'][i]; a.plot([XN - 0.035, XN + 0.035], [fn, fn], '-', color=col, lw=1.5, alpha=0.85)
        point(a, XN, res[f'{k}_dz100']['data'][i], res[f'{k}_dz100']['err'][i], col, m)
    a.set_yscale('log'); a.set_ylim(YMIN, 1.5); a.set_xlim(XN - 0.07, 0.64)
    a.set_xticks([XN] + T); a.set_xticklabels(['native\n(fit)', '0.4', '0.5', '0.6'])
    a.set_xlabel('injected noise $t$  [$(t,t,0.95)$]')
    a.set_title(f'$G_{l}$', fontsize=9); a.grid(axis='y', color='#e6e6e6', lw=0.6); a.set_axisbelow(True)
ax[0].set_ylabel('letter factor $G_\\sigma$')
# ratio panel
a = ax[3]; X = ['dz100'] + codes; xl = ['native\n(fit)', '0.4', '0.5', '0.6']
rd = []; re_ = []; rf = []; ri = []
for c in X:
    gx, gc = res[f'xzzx9_{c}'], res[f'css9_{c}']
    r = gx['data'][0] / gc['data'][0]; rd.append(r); re_.append(r * np.hypot(gx['err'][0] / gx['data'][0], gc['err'][0] / gc['data'][0]))
    rf.append(gx['fit'][0] / gc['fit'][0]); ri.append(gx['ideal'][0] / gc['ideal'][0])
xs = np.arange(4)
a.axvspan(-0.5, 0.5, color='#f3f3f3', zorder=0, lw=0)
a.bar(xs - 0.2, rd, 0.36, color='#f47230', label='measured', yerr=re_, error_kw=dict(elinewidth=1, ecolor='#444'))
a.bar(xs + 0.2, rf, 0.36, color='#fbc3a6', label='noise model')
a.plot(xs[1:], ri[1:], ':', color='#222', marker='D', ms=3, lw=1, label='noiseless circuit')
a.axhline(1, color='#999', lw=0.8); a.set_xticks(xs); a.set_xticklabels(xl, fontsize=7); a.set_xlim(-0.5, 3.5)
a.set_xlabel('injected noise $t$'); a.set_ylabel('$G_X$(XZZX) / $G_X$(CSS)'); a.set_title('$G_X$ ratio XZZX / CSS', fontsize=9)
a.set_yscale('log'); a.set_ylim(0.8, 200); a.legend(frameon=False, fontsize=6.5, loc='upper center', handlelength=1.5)
H = [Line2D([], [], color=c, marker=m, ls='', ms=5, mec='white', label=lab) for c, m, lab in C.values()]
H += [Line2D([], [], color='#444', lw=1.5, label='noise model (fit to native point)'), Line2D([], [], color='#444', lw=1.2, ls=':', label='noiseless circuit'),
      Line2D([], [], color='#444', marker=r'$\downarrow$', ls='', ms=7, label='2$\\sigma$ upper limit')]
fig.legend(handles=H, loc='lower center', ncol=6, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.05))
for j, a in enumerate(ax): a.text(-0.02 if j < 3 else -0.28, 1.08, 'abcd'[j], transform=a.transAxes, fontweight='bold', fontsize=10, ha='right')
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ('png', 'pdf'): fig.savefig(f'{REPO}/experiment/fig_expt.{ext}', dpi=300, bbox_inches='tight')
