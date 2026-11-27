import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Rate windows for the achievability theorem with a truncated second moment (general Pauli noise).
Types a in {I,X,Z,Y} = (x,z) bits 00,10,01,11.  lam = (1, lX, lZ, lY) in this order.
  pi_a = lam_a^2 / (2 kappa)                          dominant type of coset elements
  upper:  R < H(pi) - 1                               (concentration of the truncated coset sum T'  = REM annealed phase)
  lower:  R > Phi2 - log2(2 kappa) - 1                (cross term E' of the decoder bound negligible)
  Phi2 = max_{p(a,b): both marginals = pi} [ H(p) + sum p log2 |lam_{a.b} lam_a lam_b| ]   (Sinkhorn)
Old (untruncated) window for comparison: log2(nu) - 1 < R < 2 log2(2 kappa) - log2(pi1) - 1."""
import numpy as np

def lam4(lX, lY, lZ): return np.array([1.0, lX, lZ, lY])          # order I, X, Z, Y  (index = x + 2z)
MUL = np.array([[a ^ b for b in range(4)] for a in range(4)])     # Pauli product type (xor of (x,z) bits)

def H(p):
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())

def phi2(lam, pi, it=5000):
    W = np.abs(lam[MUL] * lam[:, None] * lam[None, :])
    a = np.ones(4); b = np.ones(4)
    for _ in range(it):
        a = pi / (W @ b + 1e-300); b_new = pi / (W.T @ a + 1e-300)
        if np.max(np.abs(b_new - b) / (b + 1e-300)) < 1e-12: b = b_new; break
        b = b_new
    P = a[:, None] * W * b[None, :]; m = P > 0
    return float((P[m] * np.log2(W[m] / P[m])).sum()), P

def windows(lX, lY, lZ):
    lam = lam4(lX, lY, lZ); k2 = (lam ** 2).sum(); pi = lam ** 2 / k2
    f2, _ = phi2(lam, pi)
    new = (f2 - np.log2(k2) - 1, H(pi) - 1)
    nu = np.abs(lam).sum(); p1 = (lam ** 4).sum()
    old = (np.log2(nu) - 1, 2 * np.log2(k2) - np.log2(p1) - 1)
    return new, old, np.log2(k2 / 2)       # last: log2 kappa (threshold at 0)

if __name__ == "__main__":
    print("depolarizing (eta,eta,eta):")
    for e in [3 ** -.5, 0.60, 2 ** (-2 / 3)]:
        n, o, lk = windows(e, e, e)
        print(f"  eta={e:.4f}: new window ({n[0]:.3f}, {n[1]:.3f})   old ({o[0]:.3f}, {o[1]:.3f})")
    print("\ndephasing family (a, a, 1)  [threshold a = 0; Bell grows for a > 0.5, best frame 0.445, 3-qubit code 0.31]:")
    for a in [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]:
        n, o, lk = windows(a, a, 1.0)
        print(f"  a={a:5.2f}: new ({n[0]:.4f}, {n[1]:.4f}) {'OK ' if n[0] < n[1] else 'EMPTY'}   old ({o[0]:.3f}, {o[1]:.3f}) {'OK' if o[0] < o[1] else 'EMPTY'}")
    print("\nthreshold sphere sum lam^2 = 1, lX=lY=t (kappa = 1): window just above it")
    for t in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 3 ** -.5, 0.65, 0.7]:
        z = np.sqrt(max(1 - 2 * t * t, 0)) * 1.0001 + 1e-4; n, o, lk = windows(t, t, z)
        print(f"  t={t:.3f} lZ={z:.3f}: new ({n[0]:.4f}, {n[1]:.4f}) {'OK ' if n[0] < n[1] else 'EMPTY'}   old {'OK' if o[0] < o[1] else 'EMPTY'}")
