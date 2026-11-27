# -*- coding: utf-8 -*-
"""Read-only probe of the WK_C180 chip_info object: lists every field the cloud exposes (looking for gate durations).
Usage (from this folder, with ORIGIN_API_KEY set; consumes no machine time):  python probe_chip.py
Writes chip_info_fields_<date>.json next to this script. The API key is read from the environment and never written."""
import os, json, time
from pyqpanda3 import qcloud
key = os.environ.get("ORIGIN_API_KEY")
if not key: raise SystemExit("set ORIGIN_API_KEY first")
ci = qcloud.QCloudService(api_key=key).backend("WK_C180").chip_info()
def probe(o, depth=0):
    out = {}
    for name in dir(o):
        if name.startswith("_"): continue
        try:
            v = getattr(o, name); v = v() if callable(v) else v
        except Exception as e:
            out[name] = f"<not callable without args: {type(e).__name__}>"; continue
        if isinstance(v, (int, float, str, bool)) or v is None: out[name] = v
        elif isinstance(v, (list, tuple)):
            out[name] = [probe(x, depth + 1) if depth < 1 and not isinstance(x, (int, float, str)) else x for x in v[:3]]
            out[name + "__len"] = len(v)
        else: out[name] = probe(v, depth + 1) if depth < 1 else repr(v)
    return out
res = probe(ci); f = f"chip_info_fields_{time.strftime('%Y%m%d')}.json"
json.dump(res, open(f, "w"), indent=1, default=str); print("fields:", sorted(res)); print("->", f)
