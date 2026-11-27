import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import sys, json, numpy as np; sys.path.insert(0,f'{REPO}/experiment/fit')
from fitmodel import *
D = json.load(open('analysis_full.json'))['results']; F = json.load(open('fit_dz100.json')); scz, sphi = F['best']
out = {}
for k in ('bare','css9','xzzx9'):
    for code in ('dz100','zh40','zh50','zh60'):
        g = np.array([D[f'{k}_{code}']['G'][l] for l in 'XYZ']); e = np.array([D[f'{k}_{code}']['G_err'][l] for l in 'XYZ'])
        pf = predict(k, code, shots=2_000_000, seed=7, s_cz=scz, s_phi=sphi)
        pc = predict(k, code, shots=1_000_000, seed=7, ro=RO_CAL)           # stale calibration incl. its readout
        pi = predict(k, code, shots=1_000_000, seed=7, noise=False, ro=(np.zeros(10), np.zeros(10)))
        out[f'{k}_{code}'] = dict(data=g.tolist(), err=e.tolist(), fit=pf.tolist(), calib=pc.tolist(), ideal=pi.tolist())
        print(f'{k:5s} {code:5s} data {np.round(g,3)}  fit {np.round(pf,3)}  calib {np.round(pc,3)}  ideal {np.round(pi,3)}', flush=True)
json.dump(dict(s_cz=scz, s_phi=sphi, results=out), open('model_vs_data.json','w'), indent=1)
