import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""NC conjecture check: for N = Pauli channel^{(x)n}, is max_omega F(omega) = kappa^n, attained at omega = I/d?
F(omega) = sum_{P,Q} p_P p_Q Tr[P B Q omega] Tr[Q B P omega],  B = N(omega)^{-1/2}
(= K = 2^{-H~2_down(R|A)} for the purification of omega, i.e. the learning quantity per n channel uses)."""
import numpy as np, itertools
from scipy.optimize import minimize
from scipy.linalg import sqrtm, fractional_matrix_power
P1 = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
def paulis(n):
    out = []
    for idx in itertools.product(range(4), repeat=n):
        M = np.array([[1.0 + 0j]])
        for i in idx: M = np.kron(M, P1[i])
        out.append((idx, M))
    return out
def probs1(lam):
    lx, ly, lz = lam; return np.array([(1+lx+ly+lz)/4, (1+lx-ly-lz)/4, (1-lx+ly-lz)/4, (1-lx-ly+lz)/4])
def setup(lam, n):
    p1 = probs1(lam); PS = paulis(n); pp = np.array([np.prod(p1[list(i)]) for i, _ in PS]); Ms = [M for _, M in PS]
    return pp, Ms
def F(omega, pp, Ms):
    No = sum(p * M @ omega @ M.conj().T for p, M in zip(pp, Ms))
    w, V = np.linalg.eigh(No); B = V @ np.diag(w ** -0.5) @ V.conj().T
    T = np.array([[np.trace(P @ B @ Q @ omega) for Q in Ms] for P in Ms])
    return float(np.real(np.sum(pp[:, None] * pp[None, :] * T * T.T)))
def omega_of(x, d):
    A = (x[:d*d] + 1j * x[d*d:]).reshape(d, d); W = A @ A.conj().T; return W / np.trace(W)
def maximize(lam, n, starts=20, seed=0):
    pp, Ms = setup(lam, n); d = 2 ** n; rng = np.random.default_rng(seed); best = -1
    for s in range(starts):
        x0 = rng.normal(size=2 * d * d)
        r = minimize(lambda x: -F(omega_of(x, d), pp, Ms), x0, method='Nelder-Mead' if d == 2 else 'L-BFGS-B', options=dict(maxiter=4000))
        best = max(best, -r.fun)
    return best, F(np.eye(d) / d, pp, Ms)
if __name__ == '__main__':
    for lam in [(0.6,)*3, (0.3, 0.3, 0.95), (0.8, 0.2, 0.5), (0.9, 0.1, 0.1), (0.5, 0.5, 0.0), (0.2, 0.2, 0.99)]:
        kap = (1 + sum(np.square(lam))) / 2
        for n in (1, 2):
            b, mm = maximize(lam, n, starts=12 if n == 1 else 6)
            print(lam, 'n=%d  max F %.6f   F(I/d) %.6f   kappa^n %.6f' % (n, b, mm, kap ** n), flush=True)
