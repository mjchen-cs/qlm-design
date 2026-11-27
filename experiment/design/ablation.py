import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Ablation of the designed-layer gain (exact circuit-level evaluator)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'fit'))
from exactsim import *
from fitmodel import RO_MEAS, RO_CAL, SITE
from search import layer_of
Z = (np.zeros(10), np.zeros(10))
e0, e1 = RO_MEAS; c0, c1 = RO_CAL
fix = [3, 7, 8]                                  # positions with readout defects (qubits 111, 122, 112)
RO_NODEF = (np.array([c0[i] if i in fix else e0[i] for i in range(10)]), np.array([c1[i] if i in fix else e1[i] for i in range(10)]))
LAY = {'XZZX': 'xzzx9', "XZZX'": 'xzalt9', 'designed': 'des9', 'CSS': 'css9'}
SC = [('(i) ideal circuit, injected noise only', dict(noise=False, ro=Z)),
      ('(ii) gate errors only', dict(s_cz=0.84, s_phi=0.0, ro=Z, idle_off=True)),
      ('(iii) idle dephasing only', dict(s_cz=0.0, s_phi=2.14, ro=Z, gates_off=True)),
      ('(iv) gates + idle, perfect readout', dict(s_cz=0.84, s_phi=2.14, ro=Z)),
      ('(v) + calibrated readout (no defects)', dict(s_cz=0.84, s_phi=2.14, ro=RO_CAL)),
      ('(vi) + measured readout, defects replaced', dict(s_cz=0.84, s_phi=2.14, ro=RO_NODEF)),
      ('(vii) full model (measured readout)', dict(s_cz=0.84, s_phi=2.14, ro=RO_MEAS))]
def Gfor(kind, code, kw):
    kw = dict(kw); idle_off = kw.pop('idle_off', False); gates_off = kw.pop('gates_off', False)
    d = SITE[kind]; lam = lam_of(code); ro = kw.pop('ro'); out = []
    for i, l in enumerate('XYZ'):
        if kw.get('noise', True) is False:
            ev = events(d['enc'], d['dec'], d['memory'], d['system'], lam, l, 0, 0, s_1q=0, dt=1e-12)
        else:
            dt = 1e-12 if idle_off else 0.04
            ev = events(d['enc'], d['dec'], d['memory'], d['system'], lam, l, kw['s_cz'], kw['s_phi'], s_1q=0 if gates_off else 1.0, dt=dt)
        out.append(G_exact(apply_readout(flip_dist(ev), ro), kind)[i])
    return np.array(out)
mu = lambda G: float(np.prod(np.clip(G, 1e-9, None)) ** 0.25)
res = {}
for code in ('zh50', 'dz100'):
    res[code] = {}
    for name, kw in SC:
        if code == 'dz100' and kw.get('noise', True) is False: continue
        r = {k: Gfor(v, code, kw) for k, v in LAY.items()}; m = {k: mu(G) for k, G in r.items()}
        res[code][name] = dict(G={k: v.tolist() for k, v in r.items()}, mu=m)
        print(f"{code} {name:45s} mu: " + "  ".join(f"{k} {m[k]:.4f}" for k in LAY) +
              f" | des/XZZX {m['designed']/m['XZZX']:.2f}  des/XZZX' {m['designed']/m[chr(88)+'ZZX'+chr(39)]:.2f}  XZZX'/XZZX {m[chr(88)+'ZZX'+chr(39)]/m['XZZX']:.2f}", flush=True)
json.dump(res, open(os.path.join(HERE, '..', 'ablation.json'), 'w'), indent=1)
