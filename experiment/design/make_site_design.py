import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
"""Add calculator-designed layers to site.json: des9 = CSS + H on positions DES (calculator optimum for Wukong noise, zh50),
xzalt9 = CSS + H on the other XZZX sublattice (textbook XZZX, second orientation). Same CZ network as css9/xzzx9."""
import sys, json, numpy as np
sys.path.insert(0, f'{REPO}/experiment/nc_hardware')
from circuits import outcome_probs, check_native
F = f'{REPO}/experiment/site.json'
site = json.load(open(F))
DES = [2, 6, 4, 7, 8, 9]; ALT = [6, 4, 8, 9]
def with_H(pos):
    d = dict(site['css9']); d = json.loads(json.dumps(d))
    d['enc'] = d['enc'] + [['H', [a], []] for a in pos]
    d['dec'] = [['H', [a], []] for a in pos] + d['dec']
    d['layer_H_positions'] = pos
    return d
site['des9'] = with_H(DES); site['xzalt9'] = with_H(ALT)
for k in ('des9', 'xzalt9'):
    ops = [(g, tuple(q), tuple(p)) for g, q, p in site[k]['enc'] + site[k]['dec']]
    p = outcome_probs(ops, 10); assert abs(p[0] - 1) < 1e-9, k
    print(k, 'enc+dec identity OK; native TV', round(check_native(ops, 10), 12), 'CZ', sum(g == 'CZ' for g, _, _ in ops))
json.dump(site, open(F, 'w'), indent=0)
