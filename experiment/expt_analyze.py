# -*- coding: utf-8 -*-
"""Analysis of expt_run.py data: letter factors G_X, G_Y, G_Z and mu = (G_X G_Y G_Z)^(1/4) per (memory, channel),
with tensor-product readout mitigation (asymmetric per-qubit confusion from the interleaved |0..0>/|1..1> circuits),
a circuit-level U-statistic for A_s^2 (shots of one circuit share the injected error) and a bootstrap over circuits.
  python expt_analyze.py data/MS_dryrun_dry [--nboot 200] [--mit]   (default: raw counts, the primary analysis)"""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from expt_circuits import site_circuits
LET = {1: "X", 2: "Y", 3: "Z"}

def confusion(raw, recs):
    n0 = np.zeros(10); n1 = np.zeros(10); t0 = t1 = 0
    for r in recs:
        if r["kind"] != "readout": continue
        c = raw[r["key"]]["counts"]; b = r["meta"]["policy"][-1]
        for idx, v in c.items():
            bits = (int(idx) >> (9 - np.arange(10))) & 1
            if b == "0": n0 += v * bits; t0 += v
            else: n1 += v * (1 - bits); t1 += v
    return n0 / max(t0, 1), n1 / max(t1, 1)          # P(1|0), P(0|1) per position

def mitigate(P, e0, e1):
    P = P.reshape([2] * 10)
    for q in range(10):
        C = np.array([[1 - e0[q], e1[q]], [e0[q], 1 - e1[q]]]); Ci = np.linalg.inv(C)
        P = np.moveaxis(np.tensordot(Ci, np.moveaxis(P, q, 0), axes=1), 0, q)   # position q = axis q (MSB first)
    return P.reshape(-1)

def _tables(M, n_syn):
    allb = ((np.arange(1024)[:, None] >> (9 - np.arange(10))) & 1); T = (allb @ np.array(M).T) % 2
    syn = (T[:, :n_syn] @ (1 << np.arange(n_syn))) if n_syn else np.zeros(1024, int)
    xx, zz = T[:, n_syn], T[:, n_syn + 1]; return syn, {"X": xx, "Y": (xx + zz) % 2, "Z": zz}, 2 ** n_syn

def letter_G(circuit_counts, M, n_syn, letter, P_mit=None):
    """Circuit-level estimator of G = sum_s A_s^2 / q_s.  Shots of one circuit share its injected error, so the independent units
    are circuits: A_s^2 is estimated by the U-statistic over pairs of distinct circuits, q_s by the mean.
    circuit_counts: array (C, 1024) of per-circuit outcome frequencies (rows sum to 1)."""
    syn, B, nb = _tables(M, n_syn); sg = 1 - 2 * B[letter]
    Ssyn = np.zeros((1024, nb)); Ssyn[np.arange(1024), syn] = 1
    u = circuit_counts @ Ssyn; v = (circuit_counts * sg) @ Ssyn; C = len(circuit_counts)
    q = u.mean(0); A2 = (v.sum(0) ** 2 - (v ** 2).sum(0)) / (C * (C - 1)); ok = q > 0
    return float(np.sum(A2[ok] / q[ok]))

def analyse(folder, nboot=200, mit=True, seed=0):
    man = json.load(open(os.path.join(folder, "manifest.json"))); raw = json.load(open(os.path.join(folder, "raw.json")))
    recs = [r for r in man["records"] if r["key"] in raw]; S = site_circuits()
    e0, e1 = confusion(raw, recs) if mit else (np.zeros(10), np.zeros(10))
    groups = {}
    for r in recs:
        if r["kind"] != "quantum": continue
        kind, code = r["meta"]["policy"].split("_"); groups.setdefault((kind, code, LET[r["P"][0]]), []).append(r)
    cache = {}
    def freq(r):
        if r["key"] not in cache:
            f = np.zeros(1024)
            for idx, v in raw[r["key"]]["counts"].items(): f[int(idx)] += v
            f /= f.sum()
            if mit: f = mitigate(f, e0, e1)            # per-circuit quasi-probabilities (linear: keeps the estimator unbiased)
            cache[r["key"]] = f
        return cache[r["key"]]
    def G_of(rs):
        kind = rs[0]["meta"]["policy"].split("_")[0]; d = S[kind]
        return letter_G(np.array([freq(r) for r in rs]), d["M"], d["n_syn"], LET[rs[0]["P"][0]])
    rng = np.random.default_rng(seed); res = {}
    for (kind, code, let), rs in sorted(groups.items()):
        g = G_of(rs); bs = [G_of([rs[i] for i in rng.integers(0, len(rs), len(rs))]) for _ in range(nboot)]
        res.setdefault((kind, code), {})[let] = (g, float(np.std(bs)), len(rs))
    out = {}
    for (kind, code), d in sorted(res.items()):
        G = np.array([d[l][0] for l in "XYZ"]); Gp = np.clip(G, 1e-4, None); mu = float(np.prod(Gp) ** 0.25)
        out[f"{kind}_{code}"] = dict(G={l: d[l][0] for l in "XYZ"}, G_err={l: d[l][1] for l in "XYZ"}, n_circ={l: d[l][2] for l in "XYZ"}, mu=mu)
        print(f"{kind:6s} {code:6s} mu {mu:.4f}  G " + "  ".join(f"{l} {d[l][0]:.4f}+-{d[l][1]:.4f}" for l in "XYZ"))
    json.dump(dict(readout_P1given0=e0.tolist(), readout_P0given1=e1.tolist(), results=out), open(os.path.join(folder, "analysis.json"), "w"), indent=1)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--nboot", type=int, default=200); ap.add_argument("--mit", action="store_true", help="per-circuit tensor readout mitigation (unstable; default: raw)")
    a = ap.parse_args(); analyse(a.folder, a.nboot, a.mit)
