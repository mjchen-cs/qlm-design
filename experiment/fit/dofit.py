import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import sys, json, numpy as np, time; sys.path.insert(0,f'{REPO}/experiment/fit')
from fitmodel import *
D = json.load(open(f'{REPO}/experiment/fit/analysis_full.json'))['results']
dat = {k: (np.array([D[f'{k}_dz100']['G'][l] for l in 'XYZ']), np.array([D[f'{k}_dz100']['G_err'][l] for l in 'XYZ'])) for k in ('bare','css9','xzzx9')}
def loss(scz, sphi, shots=300000):
    L = 0
    for k,(g,e) in dat.items():
        p = predict(k,'dz100',shots=shots,seed=1,s_cz=scz,s_phi=sphi); L += np.sum((p-g)**2/(e**2+0.004**2+(0.05*g)**2))
    return L
SC = np.geomspace(0.5, 8, 17); SP = np.geomspace(1, 40, 17); grid = np.zeros((17,17)); t=time.time()
for i,a in enumerate(SC):
    for j,b in enumerate(SP): grid[i,j] = loss(a,b)
i,j = np.unravel_index(grid.argmin(), grid.shape); print('coarse best', SC[i], SP[j], grid[i,j], time.time()-t, flush=True)
SC2 = np.linspace(SC[max(i-1,0)], SC[min(i+1,16)], 11); SP2 = np.linspace(SP[max(j-1,0)], SP[min(j+1,16)], 11); g2=np.zeros((11,11))
for a_,a in enumerate(SC2):
    for b_,b in enumerate(SP2): g2[a_,b_] = loss(a,b,600000)
a_,b_ = np.unravel_index(g2.argmin(), g2.shape); best=(float(SC2[a_]), float(SP2[b_])); print('fine best', best, g2.min(), flush=True)
json.dump(dict(SC=SC.tolist(),SP=SP.tolist(),grid=grid.tolist(),SC2=SC2.tolist(),SP2=SP2.tolist(),grid2=g2.tolist(),best=best,chi2=float(g2.min())), open('fit_dz100.json','w'))
