import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
"""Calibration-based prediction of the measured noiseless letter factors of the nine Bell pairs (NC experiment).
v_l = (1-4e_cz/3)^2 * idle_l(s) * idle_l(m) * readout_l * (1q gates); G_l = v_l^2; nu = (G_X G_Y G_Z)^{1/3}."""
import json, numpy as np
from scipy.optimize import minimize_scalar
chip = json.load(open(f"{REPO}/design/origin_calib_data/chip.json"))
L = json.load(open(f"{REPO}/hardware_map/origin/ed5_letters.json"))["G"]
SQ = {int(s["qubit"]): s for s in chip["single_qubits"]}
CZ = {tuple(sorted(d["qubits"])): d["fidelity"] for d in chip["double_qubits"]}
sites = [(94, 104), (92, 102), (119, 128), (131, 141), (129, 139), (112, 121), (79, 88), (40, 49), (105, 114)]
meas = np.array([[L[f"bare_dz100|{j}|{l}"] for l in (1, 2, 3)] for j in range(9)])
def predict(tau, n1=4):
    out = []
    for s, m in sites:
        a, b = SQ[s], SQ[m]; e = 1 - CZ[tuple(sorted((s, m)))]
        gate = (1 - 4 * e / 3) ** 2 * ((1 - 4 * (1 - a["gate_fidelity"]) / 3) * (1 - 4 * (1 - b["gate_fidelity"]) / 3)) ** n1
        idle = lambda q, l: np.exp(-tau / q["t2"]) if l in ("X", "Y") else np.exp(-tau / q["t1"])
        ro = lambda q: 2 * q["readout_fidelity"] - 1
        v = [gate * idle(a, "X") * idle(b, "X") * ro(a), gate * idle(a, "Y") * idle(b, "Y") * ro(a) * ro(b), gate * idle(a, "Z") * idle(b, "Z") * ro(b)]
        out.append(np.array(v) ** 2)
    return np.array(out)
nu = lambda G: np.prod(G, axis=-1) ** (1 / 3)
for s, m in sites: print(s, m, {k: SQ[s][k] for k in ("t1", "t2", "readout_fidelity", "gate_fidelity")}, {k: SQ[m][k] for k in ("t1", "t2", "readout_fidelity")}, "CZ", CZ[tuple(sorted((s, m)))])
res = minimize_scalar(lambda t: np.sum((np.log(predict(t)) - np.log(meas)) ** 2), bounds=(0, 2), method="bounded"); tau = res.x
for name, t in (("zero-parameter (tau=0)", 0.0), (f"one global tau = {tau*1000:.0f} ns", tau)):
    P = predict(t); r = np.log(P / meas)
    print(f"\n{name}: letter factors, rms log-deviation {np.sqrt(np.mean(r**2)):.3f}; per-site nu: pred vs meas")
    print("   site  nu_pred  nu_meas   ratio    letters pred / meas (X Y Z)")
    for j in range(9):
        print(f"   {j}  {nu(P[j]):.3f}   {nu(meas[j]):.3f}   {nu(P[j])/nu(meas[j]):.3f}   {np.round(P[j],3)} / {np.round(meas[j],3)}")
    c = np.corrcoef(nu(P), nu(meas))[0, 1]; cl = np.corrcoef(np.log(P).ravel(), np.log(meas).ravel())[0, 1]
    print(f"   mean nu: pred {np.exp(np.mean(np.log(nu(P)))):.3f}  meas {np.exp(np.mean(np.log(nu(meas)))):.3f};  site-level corr {c:.2f};  letter-level corr {cl:.2f}")
json.dump(dict(tau_fit_us=tau, sites=sites, meas=meas.tolist(), pred0=predict(0).tolist(), predfit=predict(tau).tolist()), open("validate_wukong.json", "w"))
