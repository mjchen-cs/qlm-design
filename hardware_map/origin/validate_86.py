import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
"""Calibration (2026-10-30 snapshot) vs directly measured Bell-pair visibilities of the 86 screened candidates (NC screening)."""
import json, numpy as np
from scipy.stats import spearmanr
from scipy.optimize import minimize_scalar
U = f"{REPO}/design/origin_calib_data"
chip = json.load(open(f"{U}/chip.json")); S = json.load(open(f"{U}/screen_resultp.json"))
SQ = {int(s["qubit"]): s for s in chip["single_qubits"]}; CZ = {tuple(sorted(d["qubits"])): d["fidelity"] for d in chip["double_qubits"]}
rows = []
for key, v in S["chains"].items():
    s, m = map(int, key.split("-")); rows.append((s, m, np.array(v["vis"], float), v["q"], v["broken"]))
chosen = {tuple(p) for p in S["chosen"]}
def pred(s, m, tau):
    a, b = SQ[s], SQ[m]; e = 1 - (CZ.get(tuple(sorted((s, m)))) or np.nan)
    g = (1 - 4 * e / 3) ** 2 * ((1 - 4 * (1 - a["gate_fidelity"]) / 3) * (1 - 4 * (1 - b["gate_fidelity"]) / 3)) ** 4 if a["gate_fidelity"] > 0 and b["gate_fidelity"] > 0 else np.nan
    i2 = lambda q: np.exp(-tau / q["t2"]) if q["t2"] else np.nan; i1 = lambda q: np.exp(-tau / q["t1"]) if q["t1"] else np.nan
    ra, rb = 2 * a["readout_fidelity"] - 1, 2 * b["readout_fidelity"] - 1
    return g * np.array([i2(a) * i2(b) * ra, i2(a) * i2(b) * ra * rb, i1(a) * i1(b) * rb])
ok = [r for r in rows if not r[4]]; bad = [r for r in rows if r[4]]
print(f"86 candidate pairs: {len(ok)} unflagged, {len(bad)} flagged faulty (letter-independent parities / Z-X mixing)")
nu = lambda v: np.prod(np.clip(v, 1e-9, None) ** 2, axis=-1) ** (1 / 3)
def loss(tau):
    P = np.array([pred(s, m, tau) for s, m, _, _, _ in ok]); M = np.array([v for _, _, v, _, _ in ok])
    good = np.isfinite(P).all(1) & (M > 0.05).all(1); return np.sum((np.log(P[good]) - np.log(M[good])) ** 2)
tau = minimize_scalar(loss, bounds=(0, 1), method="bounded").x
for lab, t in (("zero-parameter tau=0", 0.0), (f"global tau={tau*1000:.0f} ns (fit on unflagged)", tau)):
    P = np.array([pred(s, m, t) for s, m, _, _, _ in ok]); M = np.array([v for _, _, v, _, _ in ok])
    good = np.isfinite(P).all(1) & (M > 0.05).all(1)
    nP, nM = nu(P[good]), nu(M[good]); rel = nP / nM - 1
    rho, pv = spearmanr(nP, nM)
    print(f"\n{lab}: n={good.sum()} unflagged pairs with complete calibration")
    print(f"  device mean nu: pred {np.exp(np.mean(np.log(nP))):.3f}  meas {np.exp(np.mean(np.log(nM))):.3f}")
    print(f"  per-pair nu relative error: median {np.median(rel):+.3f}, IQR [{np.percentile(rel,25):+.3f}, {np.percentile(rel,75):+.3f}], |err|>20%: {np.mean(np.abs(rel)>0.2):.2f}")
    print(f"  rank correlation (Spearman) pred vs meas nu: {rho:.2f} (p={pv:.1e});  Pearson log: {np.corrcoef(np.log(nP), np.log(nM))[0,1]:.2f}")
    for li, L in enumerate("XYZ"):
        print(f"    letter {L}: Spearman {spearmanr(P[good][:, li], M[good][:, li])[0]:.2f}, median pred/meas {np.median(P[good][:, li] / M[good][:, li]):.3f}")
# can calibration flag the faulty pairs?
Pall = {(s, m): nu(pred(s, m, tau)) for s, m, _, _, _ in rows}
pb = np.array([Pall[(s, m)] for s, m, _, _, b in rows if b]); po = np.array([Pall[(s, m)] for s, m, _, _, b in rows if not b])
pb, po = pb[np.isfinite(pb)], po[np.isfinite(po)]
auc = np.mean([[1.0 if x > y else 0.5 if x == y else 0.0 for y in pb] for x in po])
print(f"\nflagged-faulty detection from calibration: predicted nu flagged {np.median(pb):.3f} vs unflagged {np.median(po):.3f}; AUC = {auc:.2f} (0.5 = no information)")
# would calibration have chosen the same 9 sites?
rank_pred = sorted([(Pall[(s, m)], (s, m)) for s, m, _, _, _ in rows if np.isfinite(Pall[(s, m)])], reverse=True)
top = [p for _, p in rank_pred[:20]]
print(f"of the 9 pairs selected by direct measurement, {sum(tuple(c) in top for c in chosen)} are in the calibration top-20; "
      f"of the calibration top-10, {sum(1 for _, p in rank_pred[:10] if any(r[4] for r in rows if (r[0], r[1]) == p))} were flagged faulty")
json.dump(dict(tau=tau), open("validate_86.json", "w"))
