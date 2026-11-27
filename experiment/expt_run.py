# -*- coding: utf-8 -*-
"""CSS vs XZZX surface-code learning memory on Wukong 180 (NCS follow-up experiment).

Site: system qubit + [[9,1]] rotated surface code (10 physical qubits; graph-state preparation, 11 CZ + 2 SWAP, decoder = inverse),
compared with an uncoded Bell pair (system qubit + 1 memory qubit). Protocol identical to the NC experiment (hardware/run.py): every
circuit draws a letter X/Y/Z, a Pauli twirl on the system qubit from the commutant of the letter, and a Pauli error on every memory
qubit from the injected channel (codes: dz100 = noiseless reference, zh40/zh50/zh60 = (t, t, 0.95)); then decoder and Z readout of
all qubits. CSS and XZZX differ ONLY by single-qubit gates (identical CZ/SWAP network).

Re-uses the NC repository modules (circuits.native_1q / to_qprog, cloud.OriginRunner / DryRunner). The API key is read from
ORIGIN_API_KEY and never written. Runs are resumable (jobs.json / raw.json in data/<tag>).

  python expt_run.py --mode dryrun --tag _dry             # offline rehearsal (exact simulation + readout flips) -- run this first
  python expt_run.py --check                              # compile check: native_1q keeps the circuits exact (TV distance)
  python expt_run.py --mode origin --tag _main            # real run (prints the circuit and shot count first)
  python expt_analyze.py data/MS_origin_main              # letter factors G, mu, with readout mitigation and bootstrap errors
"""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
NC_HW = os.path.join(HERE, "nc_hardware")
sys.path.insert(0, NC_HW); sys.path.insert(0, HERE)
from circuits import sample_commutant, pauli_ops, counts_to_logical, native_1q, check_native, outcome_probs   # NC modules
from expt_circuits import site_circuits, KINDS

FAM = {"dz": lambda t: (t, t, 1.0), "zh": lambda t: (t, t, 0.95)}
def pauli_probs(lam):
    lx, ly, lz = lam
    q = np.clip(np.array([(1 + lx + ly + lz), (1 + lx - ly - lz), (1 - lx + ly - lz), (1 - lx - ly + lz)]) / 4, 0, None); return q / q.sum()

def build(a, rng, S):
    recs = []
    chans = {c: FAM[c[:2]](int(c[2:]) / 100) for c in a.ch.split(",")}
    for kind in a.kinds.split(","):
        enc, sysq, mem = S[kind]["enc"], S[kind]["system"], S[kind]["memory"]
        for code, lam in chans.items():
            pp = pauli_probs(lam)
            for r in range(a.circ):
                P = int(rng.integers(1, 4))
                ops = list(enc) + [("BARRIER", tuple(range(10)), ())]
                ops += pauli_ops(sample_commutant([P], rng), [sysq])
                ops += pauli_ops([int(rng.choice(4, p=pp)) for _ in mem], mem)
                ops += [("BARRIER", tuple(range(10)), ())] + S[kind]["dec"]
                recs.append(dict(key=f"MS_{kind}_{code}_{r}", nq=10, kind="quantum", P=[P], ops=ops, shots=a.shots,
                                 meta=dict(rep=r, policy=f"{kind}_{code}")))
    for r in range(a.ro):
        for b in (0, 1):
            recs.append(dict(key=f"MS_ro{b}_{r}", nq=10, kind="readout", P=[0], shots=a.shots,
                             ops=[("X", (q,), ()) for q in range(10)] if b else [], meta=dict(rep=r, policy=f"ro{b}")))
    return recs

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["dryrun", "origin"], default="dryrun")
    ap.add_argument("--kinds", default="bare,css9,xzzx9"); ap.add_argument("--ch", default="dz100,zh40,zh50,zh60")
    ap.add_argument("--circ", type=int, default=4000); ap.add_argument("--shots", type=int, default=40)
    ap.add_argument("--ro", type=int, default=150); ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--tag", default=""); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--noflip", action="store_true", help="dry run without readout flips"); ap.add_argument("--verify_topology", action="store_true", help="check that every coupler used is in the current backend topology (needs ORIGIN_API_KEY, no machine time)"); ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt"); ap.add_argument("--nowait", action="store_true", help="origin: collect finished jobs only (status query), skip unfinished ones")
    a = ap.parse_args()
    S = site_circuits()
    if a.verify_topology:
        from pyqpanda3 import qcloud
        key = os.environ.get("ORIGIN_API_KEY")
        if not key: raise SystemExit("set ORIGIN_API_KEY first")
        cb = qcloud.QCloudService(api_key=key).backend("WK_C180").chip_info().get_chip_backend()
        topo = {tuple(sorted(map(int, e))) for e in cb.chip_topology_edges}
        used = set()
        for kind in KINDS:
            for g, q, p in S[kind]["enc"]:
                if g == "CZ": used.add(tuple(sorted((S["phys"][q[0]], S["phys"][q[1]]))))
        missing = sorted(used - topo)
        print(f"backend topology: {len(topo)} couplers; used by the experiment: {sorted(used)}")
        print("ALL USED COUPLERS AVAILABLE" if not missing else f"MISSING couplers: {missing}")
        return
    if a.check:
        rng = np.random.default_rng(0)
        for kind in KINDS:
            ops = S[kind]["enc"] + S[kind]["dec"]
            print(kind, "native compilation TV distance (enc+dec):", round(check_native(ops, 10), 12),
                  "| CZ count:", sum(g == "CZ" for g, _, _ in native_1q(ops)),
                  "| RPHI pulses:", sum(g == "RPHI" for g, _, _ in native_1q(ops)))
        print("physical qubits (position 0..9):", S["phys"]); return
    rng = np.random.default_rng(a.seed); recs = build(a, rng, S); np.random.default_rng(a.seed + 7).shuffle(recs)
    out = os.path.join(HERE, "data", f"MS_{a.mode}{a.tag}"); os.makedirs(out, exist_ok=True)
    man_f, raw_f, jobs_f = (os.path.join(out, f) for f in ("manifest.json", "raw.json", "jobs.json"))
    json.dump(dict(mode=a.mode, phys=S["phys"], args=vars(a), site={k: {kk: vv for kk, vv in v.items() if kk not in ("enc", "dec")}
               for k, v in S.items() if k != "phys"}, n_circuits=len(recs), records=[{k: v for k, v in r.items() if k != "ops"} for r in recs]),
              open(man_f, "w"), indent=1)
    tot = sum(r["shots"] for r in recs)
    print(f"[{a.mode}] {len(recs)} circuits, {tot} shots on physical qubits {S['phys']}; est. machine time ~{tot / 160000 * 150:.0f} s", flush=True)
    if a.mode == "origin":
        _raw = json.load(open(raw_f)) if os.path.exists(raw_f) else {}; _jobs = json.load(open(jobs_f)) if os.path.exists(jobs_f) else {}
        _pend = {k for j in _jobs.values() for k in j["keys"]}; _todo = sum(1 for r in recs if r["key"] not in _raw and r["key"] not in _pend)
        print(f"  already collected {len(_raw)}, submitted-but-pending {len(_pend - set(_raw))}, still to submit {_todo}")
        if _todo and not a.yes and input(f"submit {_todo} new circuits to WK_C180? [y/N] ").strip().lower() != "y": return
        from cloud import OriginRunner; runner = OriginRunner(S["phys"])
    else:
        from cloud import DryRunner
        chip = json.load(open(os.path.join(HERE, "chip_20261126.json")))
        ro = {int(s["qubit"]): s["readout_fidelity"] for s in chip["single_qubits"]}
        runner = DryRunner([0.0 if a.noflip else 1 - ro[q] for q in S["phys"]])
    raw = json.load(open(raw_f)) if os.path.exists(raw_f) else {}
    jobs = json.load(open(jobs_f)) if os.path.exists(jobs_f) else {}
    pending = {k for j in jobs.values() for k in j["keys"]}
    todo = [r for r in recs if r["key"] not in raw and r["key"] not in pending]
    for i in range(0, len(todo), a.batch):
        part = todo[i:i + a.batch]; jid = runner.submit(part, a.shots)
        jobs[jid] = dict(keys=[r["key"] for r in part], shots=a.shots, submitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(jobs, open(jobs_f, "w"), indent=1); print(f"  submitted {jid}: {len(part)} circuits", flush=True)
    failed = []
    for jid, j in jobs.items():
        if all(k in raw for k in j["keys"]): continue
        if hasattr(runner, "n_expected"): runner.n_expected[jid], runner.shots_of[jid] = len(j["keys"]), j["shots"]
        if a.mode == "origin" and a.nowait:                 # collect only what is finished; never block on a slow job
            st = runner.status(jid)
            if st == "FAILED": failed.append(jid); print(f"  {jid}: FAILED ({runner.error(jid)}) -> re-submitted on the next call", flush=True); continue
            if st != "FINISHED": print(f"  {jid}: {st} (skipped)", flush=True); continue
        try:
            counts, info = runner.fetch(jid)
        except Exception as e:
            if type(e).__name__ == "JobFailed": failed.append(jid); print(f"  {e} -> re-submitted on the next call", flush=True); continue
            raise
        for k, c in zip(j["keys"], counts): raw[k] = dict(counts=counts_to_logical(c, 10), job=jid)
        j.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), info=info)
        json.dump(raw, open(raw_f, "w")); json.dump(jobs, open(jobs_f, "w"), indent=1, default=str)
        print(f"  collected {jid}", flush=True)
    for jid in failed: jobs.pop(jid, None)
    json.dump(jobs, open(jobs_f, "w"), indent=1, default=str)
    print(f"done: {len(raw)}/{len(recs)} circuits in {out}")

if __name__ == "__main__":
    main()
