import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, numpy as np, stim
sys.path.insert(0, f'{REPO}/theory')
from circuit_level import CircuitMemory
import exact_codes as ex
# (1) e = 0: circuit-level == exact i.i.d. computation for the code (U Z_anc U^dag, U X/Z_data U^dag)
cm = CircuitMemory(8, 3, 4, seed=1); lam = (0.7, 0.6, 0.8)
a = cm.mu_circuit(0.0, lam); b = ex.metrics(ex.joint_table(*ex.code_from_tableau(cm.U, 3), lam), 3)
print("e=0: circuit-level mu", a["mu"], " exact iid", b["mu"], " |diff|", abs(a["mu"] - b["mu"]))
# (2) independent stim Monte Carlo with gate noise: compare P(s, Lx) and P(s, Lz)
m, k, d, e = 6, 2, 3, 0.02; cm = CircuitMemory(m, k, d, seed=3); lam = (0.8, 0.8, 0.9)
P = cm.joint(cm.mechanisms(e, lam))            # [L, s], L bits: x (k) then z (k) -> index Lx + 2^k Lz
r = m - k
def build(basis):
    c = stim.Circuit()
    if basis == "X": c.append("H", range(k))
    def apply(L, noisy):
        for (q, g) in L:
            c.append(g.to_circuit("elimination"), []) if False else None
            for inst in g.to_circuit("elimination"):
                c.append(inst.name, [q[t.value] for t in inst.targets_copy()], inst.gate_args_copy())
            if noisy: c.append("DEPOLARIZE2", list(q), 5 * e / 4)
    for L in cm.enc: apply(L, True)
    lX, lY, lZ = lam; c.append("PAULI_CHANNEL_1", range(m), [(1 + lX - lY - lZ) / 4, (1 - lX + lY - lZ) / 4, (1 - lX - lY + lZ) / 4])
    for L in cm.dec: apply(L, True)
    if basis == "X": c.append("H", range(k))
    c.append("M", range(m)); return c
for basis, name in (("Z", "x"), ("X", "z")):
    c = build(basis); shots = 400000
    s = c.compile_sampler().sample(shots).astype(np.int64)
    # data measured in Z detects the x-part of the logical frame (input |0>), in X (after H) the z-part (input |+>)
    syn = (s[:, k:] * (1 << np.arange(r))).sum(1); lg = (s[:, :k] * (1 << np.arange(k))).sum(1)
    mc = np.bincount(syn * 2 ** k + lg, minlength=2 ** (r + k)).reshape(2 ** r, 2 ** k) / shots
    Pr = P.reshape(2 ** k, 2 ** k, 2 ** r)          # [Lz, Lx, s]
    ex_ = Pr.sum(0).T if name == "x" else Pr.sum(1).T   # [s, Lx] or [s, Lz]
    print(f"basis {basis}: max |P_exact - P_MC| = {np.abs(ex_ - mc).max():.4f}  (MC std ~ {np.sqrt(ex_.max()/shots):.4f})")
