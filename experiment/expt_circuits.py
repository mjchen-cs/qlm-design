# -*- coding: utf-8 -*-
"""Loads site.json (generated and verified in the cloud workspace by make_site.py): gate lists in the NC format on positions 0..9,
physical qubits, system / memory positions after encoding, and decode matrices M (rows = target generators: n_syn syndromes,
then X_s X_L and Z_s Z_L; columns = measured positions)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("bare", "css9", "xzzx9", "des9", "xzalt9")
def site_circuits(f=os.path.join(HERE, "site.json")):
    s = json.load(open(f)); out = dict(phys=s["phys"])
    for k in KINDS:
        d = dict(s[k]); d["enc"] = [(g, tuple(q), tuple(p)) for g, q, p in d["enc"]]; d["dec"] = [(g, tuple(q), tuple(p)) for g, q, p in d["dec"]]
        out[k] = d
    return out
