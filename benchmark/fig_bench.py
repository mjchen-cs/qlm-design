import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6, 'lines.markersize': 4})
E = json.load(open('bench_exact.json')); S = json.load(open('bench_smallr.json')); M = json.load(open('bench_sampling.json'))
fig, ax = plt.subplots(1, 2, figsize=(7.08, 2.75))
mb = [r['m'] for r in E if 't_brute' in r]; tb = [r['t_brute'] for r in E if 't_brute' in r]
mj = [r['m'] for r in E if 't_joint' in r]; tj = [r['t_joint'] for r in E if 't_joint' in r]
ax[0].semilogy(mb, tb, 'o-', c='#999999', label=r'brute force over $4^m$ errors (all letters)')
ax[0].semilogy(mj, tj, 's-', c='#e3a33b', label=r'joint WHT, $2^{m+k}$ (all letters)')
s1 = [r for r in S if r['m'] == 2 * r['r']]; s2 = [r for r in S if r['r'] == 16]
ax[0].semilogy([r['m'] for r in s1], [64 * r['t_per_letter'] for r in s1], 'D-', c='#1f4e8c', label=r'stabilizer-group WHT, $2^r$, rate 1/2 (64 letters)')
ax[0].semilogy([r['m'] for r in s2], [64 * r['t_per_letter'] for r in s2], 'D--', c='#6a9fd4', label=r'stabilizer-group WHT, fixed $r=16$ (64 letters)')
mc = {72: 86 / 12, 90: 133 / 12, 108: 155 / 12, 144: 480 / 24, 288: 490 / 12}   # s per letter, scan_family logs (AIS + PT, beta = 1.5)
ax[0].semilogy(list(mc), [12 * v for v in mc.values()], '^-', c='#31a354', label='MC variational bound, sparse BB codes (12 letters)')
ax[0].set_xlabel('block length m'); ax[0].set_ylabel('wall-clock time (s), single CPU core'); ax[0].legend(fontsize=6, loc='lower right')
ax[0].set_title('$\\mathbf{a}$  cost of evaluating the learning factor', fontsize=8, loc='left'); ax[0].set_xlim(0, 300)
ax[1].semilogy([r['m'] for r in M], [r['N_for_10pct'] for r in M], 'o-', c='#c0392b', label='direct sampling: samples for 10% accuracy of $G_\\sigma$')
ax[1].semilogy([r['m'] for r in M], [r['G_true'] for r in M], 's--', c='#555555', label=r'true $G_\sigma$ (one letter)')
ax[1].axhline(1.6e5, ls=':', c='k', lw=1); ax[1].text(7.6, 2.5e5, 'one hardware setting\n(160k shots)', fontsize=6, ha='left', va='bottom')
ax[1].set_xlabel('block length m (random [[m, m/2]] codes, depolarizing 0.6)'); ax[1].legend(fontsize=6, loc='center left', bbox_to_anchor=(0.02, 0.37))
ax[1].set_title('$\\mathbf{b}$  why sampling does not scale', fontsize=8, loc='left')
plt.tight_layout(); plt.savefig('fig_bench.png', dpi=200); plt.savefig('fig_bench.pdf')
