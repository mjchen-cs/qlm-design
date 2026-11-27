import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = json.load(open('model_vs_data.json'))['results']
plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
COL = {'bare': '#7a7a7a', 'css9': '#257de0', 'xzzx9': '#f47230'}; MK = {'X': 'o', 'Y': 's', 'Z': '^'}
for j, key in enumerate(['calib', 'fit']):
    a = ax[j]
    for k, v in R.items():
        kind, code = k.split('_')
        for i, l in enumerate('XYZ'):
            d, e, p = v['data'][i], v['err'][i], v[key][i]
            if d - 2 * e <= 0: continue
            a.errorbar(p, d, yerr=e, fmt=MK[l], color=COL[kind], mfc=COL[kind] if code != 'dz100' else 'white', ms=4, elinewidth=0.7, mew=0.8)
    a.plot([1e-3, 1.2], [1e-3, 1.2], ':', color='#888'); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(2e-3, 1.2); a.set_ylim(2e-3, 1.2)
    a.set_xlabel('predicted letter factor'); a.set_ylabel('measured letter factor')
    a.set_title(['$\\mathbf{a}$  calibration only (no fit)', '$\\mathbf{b}$  two-parameter model (fit to native points)'][j], loc='left', fontsize=8)
from matplotlib.lines import Line2D
H = [Line2D([], [], color=c, marker='o', ls='', label=n) for n, c in (('Bell pair', '#7a7a7a'), ('CSS', '#257de0'), ('XZZX', '#f47230'))] + \
    [Line2D([], [], color='#555', marker=MK[l], ls='', label=f'$G_{l}$') for l in 'XYZ'] + [Line2D([], [], color='#555', marker='o', mfc='white', ls='', label='native (fit points)')]
ax[1].legend(handles=H, fontsize=6, frameon=False, loc='upper left')
fig.tight_layout(); [fig.savefig(f'{REPO}/experiment/ed_model.{e}', dpi=300, bbox_inches='tight') for e in ('pdf', 'png')]
