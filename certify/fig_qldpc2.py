import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fam = [r for r in json.load(open('family_exact.json')) if r['noise'][0] == 'bias' and r['code'].startswith('BB')]
names = [r['code'].replace('BB', '') for r in fam]
plain = [r['thr_code'] for r in fam]; rnd = [r['thr_random'] for r in fam]
deform_best = {'[[18,4]]': 0.363, '[[18,8]]': 0.367, '[[24,4]]': np.nan, '[[24,8]]': 0.334, '[[30,8]]': 0.377}
opt = {'[[18,8]]': 0.3265, '[[24,8]]': 0.3010}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(names)); w = 0.2
ax[0].bar(x - 1.5 * w, plain, w, label='BB (plain)', color='#b0b0b0')
ax[0].bar(x - 0.5 * w, [deform_best[n] for n in names], w, label='BB + random 1-qubit Clifford layer', color='#6a9fd4')
ax[0].bar(x + 0.5 * w, [opt.get(n, np.nan) for n in names], w, label='BB + optimised layer (fresh letters)', color='#1f4e8c')
ax[0].bar(x + 1.5 * w, rnd, w, label='random Clifford code, same [[m,k]]', color='#e3a33b')
ax[0].axhline(0.513, ls='--', c='k', lw=1); ax[0].text(-0.45, 0.525, 'no code (Bell pairs)', fontsize=8)
ax[0].axhline(0.221, ls=':', c='r', lw=1); ax[0].text(-0.45, 0.232, r'$\sum\lambda^2=1$', fontsize=8, color='r')
ax[0].set_xticks(x); ax[0].set_xticklabels(names); ax[0].set_ylabel(r'learning threshold $t^*$, noise $(t,t,0.95)$ (lower = better)')
ax[0].set_ylim(0, 0.85); ax[0].legend(fontsize=7, loc='upper right', ncol=2); ax[0].set_title('$\\mathbf{a}$  exact, small bivariate-bicycle codes', fontsize=10, loc='left')
d = json.load(open('scan_family.json')); cols = {'[[72,12,6]]': '#9ecae1', '[[90,8,10]]': '#a1d99b', '[[108,8,10]]': '#31a354', '[[144,12,12]]': '#08519c', '[[288,12,18]]': '#756bb1'}
for name, c in cols.items():
    rr = [r for r in d if r['code'] == name]
    if name == '[[144,12,12]]': rr = [r for r in rr if r['nsig'] == 24]
    rr = sorted(rr, key=lambda r: r['t'])
    ax[1].errorbar([r['t'] for r in rr], [r['mu_cons'] for r in rr], [r['se'] for r in rr], marker='o', c=c, label=name, capsize=3)
ax[1].axhline(0.5, ls='--', c='k', lw=1); ax[1].set_xlabel('t'); ax[1].set_ylabel(r'conservative lower bound on $\mu$ ($\beta=1.5$)')
ax[1].set_title('$\\mathbf{b}$  BB codes + random 1-qubit Clifford layer (MC lower bounds)', fontsize=10, loc='left'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig_qldpc.png', dpi=200); plt.savefig('fig_qldpc.pdf')
