# -*- coding: utf-8 -*-
"""Same estimator as expt_analyze.py (circuit-level U-statistic, raw counts, bootstrap over circuits), but per-circuit
syndrome-resolved vectors u, v are computed once per group, so the bootstrap only resamples small (C x 2^n_syn) arrays.
Usage: python expt_analyze_fast.py data\\MS_origin_main [--nboot 1000] [--out analysis_full.json]"""
import os, json, argparse, numpy as np
from expt_analyze import _tables, LET
from expt_circuits import site_circuits

def G_from_uv(u, v):
    C = len(u); q = u.mean(0); A2 = (v.sum(0) ** 2 - (v ** 2).sum(0)) / (C * (C - 1)); ok = q > 0
    return float(np.sum(A2[ok] / q[ok]))

def analyse(folder, nboot=1000, out="analysis_full.json", seed=0):
    man = json.load(open(os.path.join(folder, "manifest.json"))); raw = json.load(open(os.path.join(folder, "raw.json")))
    S = site_circuits(); groups = {}
    for r in man["records"]:
        if r["kind"] != "quantum" or r["key"] not in raw: continue
        kind, code = r["meta"]["policy"].split("_"); groups.setdefault((kind, code, LET[r["P"][0]]), []).append(r)
    rng = np.random.default_rng(seed); res = {}
    for (kind, code, let), rs in sorted(groups.items()):
        d = S[kind]; syn, B, nb = _tables(d["M"], d["n_syn"]); sg = 1 - 2 * B[let]
        u = np.zeros((len(rs), nb)); v = np.zeros((len(rs), nb))
        for i, r in enumerate(rs):
            cnt = raw[r["key"]]["counts"]; tot = sum(cnt.values())
            for idx, c in cnt.items():
                k = int(idx); u[i, syn[k]] += c / tot; v[i, syn[k]] += sg[k] * c / tot
        g = G_from_uv(u, v); C = len(rs)
        bs = np.array([G_from_uv(u[ix], v[ix]) for ix in (rng.integers(0, C, C) for _ in range(nboot))])
        res.setdefault((kind, code), {})[let] = (g, float(bs.std()), C)
    out_d = {}
    for (kind, code), d in sorted(res.items()):
        G = np.array([d[l][0] for l in "XYZ"]); mu = float(np.prod(np.clip(G, 1e-4, None)) ** 0.25)
        out_d[f"{kind}_{code}"] = dict(G={l: d[l][0] for l in "XYZ"}, G_err={l: d[l][1] for l in "XYZ"}, n_circ={l: d[l][2] for l in "XYZ"}, mu=mu)
        print(f"{kind:6s} {code:6s} mu {mu:.4f}  G " + "  ".join(f"{l} {d[l][0]:.4f}+-{d[l][1]:.4f} (C={d[l][2]})" for l in "XYZ"), flush=True)
    json.dump(dict(estimator="circuit U-statistic, raw counts", nboot=nboot, results=out_d), open(os.path.join(folder, out), "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--nboot", type=int, default=1000); ap.add_argument("--out", default="analysis_full.json")
    a = ap.parse_args(); analyse(a.folder, a.nboot, a.out)
