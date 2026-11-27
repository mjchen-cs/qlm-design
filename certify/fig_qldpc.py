import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fam = [r for r in json.load(open('family_exact.json')) if r['noise'][0] == 'bias' and r['code'].startswith('BB')]
names = [r['code'].replace('BB', '') for r in fam]
plain = [r['thr_code'] for r in fam]; rnd = [r['thr_random'] for r in fam]
deform_rand = {'[[18,4]]': (0.363, 0.447), '[[18,8]]': (0.367, 0.438), '[[24,4]]': (np.nan, np.nan), '[[24,8]]': (0.334, 0.470), '[[30,8]]': (0.377, 0.466)}
opt = {'[[18,8]]': 0.3265, '[[24,8]]': 0.3010}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(names)); w = 0.2
ax[0].bar(x - 1.5 * w, plain, w, label='BB (plain)', color='#b0b0b0')
lo = [deform_rand[n][0] for n in names]; hi = [deform_rand[n][1] for n in names]
ax[0].bar(x - 0.5 * w, lo, w, label='BB + random local Clifford (best of 5)', color='#6a9fd4')
ax[0].bar(x + 0.5 * w, [opt.get(n, np.nan) for n in names], w, label='BB + optimised local Clifford', color='#1f4e8c')
ax[0].bar(x + 1.5 * w, rnd, w, label='random Clifford code, same [[m,k]]', color='#e3a33b')
ax[0].axhline(0.513, ls='--', c='k', lw=1); ax[0].text(len(names) - 0.6, 0.522, 'no code (Bell)', ha='right', fontsize=8)
ax[0].axhline(0.221, ls=':', c='r', lw=1); ax[0].text(len(names) - 0.55, 0.19, r'threshold $\sum\lambda^2=1$', ha='right', va='top', fontsize=8, color='r', bbox=dict(fc='white', ec='none', pad=1))
ax[0].set_xticks(x); ax[0].set_xticklabels(names); ax[0].set_ylabel(r'threshold $t^*$  (noise $(t,t,0.95)$, lower is better)')
ax[0].set_ylim(0, 0.75); ax[0].legend(fontsize=7, loc='upper left'); ax[0].set_title('$\\mathbf{a}$  exact, small bivariate-bicycle codes', fontsize=10, loc='left')
g = json.load(open('scan_gross2.json'))
for beta, c in [(1.5, '#1f4e8c'), (1.0, '#6a9fd4')]:
    rr = sorted([r for r in g if r['beta'] == beta], key=lambda r: r['t'])
    ax[1].errorbar([r['t'] for r in rr], [r['mu_cons'] for r in rr], [r['se_cons'] for r in rr], marker='o', c=c, label=r'variational bound, $\beta=%.1f$' % beta, capsize=3)
ax[1].axhline(0.5, ls='--', c='k', lw=1); ax[1].set_xlabel('t'); ax[1].set_ylabel(r'lower bound on $\mu$')
ax[1].set_title('$\\mathbf{b}$  deformed [[144,12,12]]: MC lower bounds vs $\\beta$', fontsize=10, loc='left'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig_beta_scan.png', dpi=200); plt.savefig('fig_beta_scan.pdf')
