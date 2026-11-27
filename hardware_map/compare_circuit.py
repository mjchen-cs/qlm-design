import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import sys, json, time, numpy as np
sys.path.insert(0, f'{REPO}/theory')
from scipy.optimize import brentq
from circuit_level import CircuitMemory
res = []
noises = {"depol 0.70": (0.70, 0.70, 0.70), "depol 0.75": (0.75, 0.75, 0.75), "bias (0.40,0.40,0.95)": (0.40, 0.40, 0.95), "T2/T1=0.12 idle": None}
for (m, k) in ((12, 6), (12, 4), (14, 4)):
    for d in (8, 12):
        for seed in (0, 1):
            cm = CircuitMemory(m, k, d, seed=seed)
            for nname, lam in noises.items():
                if lam is None:   # Wukong-like: tau/T1 such that bare Bell mu ~ 0.65, T2 = 0.12 T1
                    t = 0.03; lam = (np.exp(-t / .12), np.exp(-t / .12), np.exp(-t))
                for e in (0.001, 0.003, 0.01):
                    t0 = time.time(); mc = cm.mu_circuit(e, lam)["mu"]; mp = cm.mu_pheno(e, lam)["mu"]; m0 = cm.mu_pheno(0, lam)["mu"]
                    f = lambda c: cm.mu_pheno(c * e, lam)["mu"] - mc
                    try: c_eff = brentq(f, 0.05, 20, xtol=1e-3)
                    except ValueError: c_eff = np.nan
                    res.append(dict(m=m, k=k, d=d, seed=seed, noise=nname, lam=list(lam), e=e, mu_circuit=mc, mu_pheno=mp, mu_noiseless_gates=m0, c_eff=c_eff))
                    json.dump(res, open("compare_circuit.json", "w"))
                    print(f"[[{m},{k}]] d={d} s{seed} {nname:22s} e={e:.3f}: mu circuit {mc:.4f}  pheno {mp:.4f}  (no gate noise {m0:.4f})  c_eff={c_eff:.2f}  {time.time()-t0:.0f}s", flush=True)
