import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import csv, numpy as np, os
U = f"{REPO}/design"
def ibm(name):
    q = list(csv.DictReader(open(f"{U}/ibm_calib_data/{name}/qubits.csv")))
    g = list(csv.DictReader(open(f"{U}/ibm_calib_data/{name}/gates.csv")))
    T1 = np.array([float(r["T1 (us)"]) if r["T1 (us)"] else np.nan for r in q])
    T2 = np.array([float(r["T2 (us)"]) if r["T2 (us)"] else np.nan for r in q])
    ro = np.array([float(r["readout_error"]) if r["readout_error"] else np.nan for r in q])
    cz = [r for r in g if r["gate"] == "cz"]
    e2 = np.array([float(r["gate_error"]) for r in cz if r["gate_error"]]); t2q = np.array([float(r["gate length (ns)"] if "gate length (ns)" in r else r["gate_length (ns)"]) for r in cz])
    sx = [r for r in g if r["gate"] == "sx"]; e1 = np.array([float(r["gate_error"]) for r in sx if r["gate_error"]])
    return dict(name=name, vendor="IBM", T1=T1, T2=T2, e2=e2[(e2 > 0) & (e2 < 0.5)], e1=e1, t2q=np.median(t2q), ro=ro)
def google(name):
    q = list(csv.DictReader(open(f"{U}/google_calib_data/{name}/qubits.csv")))
    g = list(csv.DictReader(open(f"{U}/google_calib_data/{name}/gates.csv")))
    T1 = np.array([float(r["single_qubit_idle_t1_micros"]) if r["single_qubit_idle_t1_micros"] else np.nan for r in q])
    e1 = np.array([float(r["single_qubit_rb_pauli_error_per_gate"]) for r in q if r["single_qubit_rb_pauli_error_per_gate"]])
    col = "two_qubit_parallel_sqrt_iswap_gate_xeb_pauli_error_per_cycle"
    e2p = np.array([float(r[col]) for r in g if r.get(col)])
    ro = np.array([0.5 * (float(r["single_qubit_p00_error"]) + float(r["single_qubit_p11_error"])) for r in q])
    # XEB Pauli error per cycle (2-qubit gate + single-qubit layer); convert to average gate infidelity e_avg = p * 4/5 for d = 4
    T2 = np.array([float(r["t2_us"]) if r.get("t2_us") else np.nan for r in q]) if "t2_us" in q[0] else np.full_like(T1, np.nan)
    return dict(name=name, vendor="Google", T1=T1, T2=T2, e2=e2p * 0.8, e1=e1 * 0.5, t2q=32.0, ro=ro)
DEVICES = [ibm("ibm_fez"), ibm("ibm_kingston"), ibm("ibm_marrakesh"), google("weber"), google("rainbow")]
if __name__ == "__main__":
    for d in DEVICES:
        r = d["T2"] / d["T1"]
        print(f"{d['name']:14s} n={len(d['T1']):3d}  T1 med {np.nanmedian(d['T1']):6.1f} us  T2 med {np.nanmedian(d['T2']):6.1f} us  "
              f"T2/T1 med {np.nanmedian(r):.2f} (frac T2>2T1: {np.nanmean(r>2):.2f})  e2q med {np.median(d['e2']):.4f}  "
              f"2q len {d['t2q']:.0f} ns  1q err {np.median(d['e1']):.1e}  readout {np.nanmedian(d['ro']):.3f}")

def quafu(name):
    import json
    d = json.load(open(f"{U}/quafu_calib_data/{name}_calib_full.json"))["full_info"]
    qi = d["qubits_info"]
    T1 = np.array([float(v.get("T1", np.nan) or np.nan) for v in qi.values()]); T2 = np.array([float(v.get("T2", np.nan) or np.nan) for v in qi.values()])
    e1 = np.array([1 - float(v["single_qubit_gate_fidelity"]) for v in qi.values() if v.get("single_qubit_gate_fidelity")])
    cz = [1 - float(v["CZ"]["fidelity"]) for v in d["topological_structure"].values() if isinstance(v, dict) and "CZ" in v and v["CZ"].get("fidelity")]
    t1q = np.median([float(v.get("single_qubit_gate_duration", 40)) for v in qi.values()])
    return dict(name=name, vendor="Quafu", T1=T1, T2=T2, e2=np.array([e for e in cz if 0 < e < 0.5]), e1=e1, t2q=float(t1q) * 1.5,
                ro=np.full_like(T1, np.nan), date=d["calibration_time"], nq=len(qi))
QUAFU = [quafu(n) for n in ["Baihua", "Baiwang", "Dongling", "Haituo", "Miaofeng", "ScQ-P102", "ScQ-P10", "ScQ-P18", "ScQ-P21", "Xiang", "Yunmeng"]]
