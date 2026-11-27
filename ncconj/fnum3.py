import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import numpy as np, sys
from scipy.optimize import minimize
sys.path.insert(0, '.')
from fnum import setup, omega_of
def Fv(omega, pp, Ms):
    No = np.einsum('p,pij,jk,plk->il', pp, Ms, omega, Ms.conj())
    w, V = np.linalg.eigh(No); B = V @ np.diag(w ** -0.5) @ V.conj().T
    BQw = np.einsum('ij,qjk,kl->qil', B, Ms, omega)
    T = np.einsum('pij,qji->pq', Ms, BQw)
    return float(np.real(np.sum(pp[:, None] * pp[None, :] * T * T.T)))
for lam in [(0.6,)*3, (0.3, 0.3, 0.95), (0.8, 0.2, 0.5)]:
    pp, Ms = setup(lam, 3); Ms = np.array(Ms); d = 8; rng = np.random.default_rng(0); best = -1
    for s in range(4):
        r = minimize(lambda x: -Fv(omega_of(x, d), pp, Ms), rng.normal(size=2 * d * d), method='L-BFGS-B', options=dict(maxiter=300))
        best = max(best, -r.fun)
    kap = (1 + sum(np.square(lam))) / 2
    print(lam, 'n=3 max F %.6f  F(I/8) %.6f  max(1,kappa)^3 %.6f' % (best, Fv(np.eye(8) / 8, pp, Ms), max(1, kap) ** 3), flush=True)
