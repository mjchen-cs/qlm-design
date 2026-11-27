# -*- coding: utf-8 -*-
"""Move unfinished (stuck) jobs out of jobs.json so that expt_run.py re-submits their circuits on the next call.
The stuck job IDs are kept in stuck_jobs.json (for Origin support / possible later collection); jobs.json is backed up first.
Usage:  python requeue_stuck.py data\\MS_origin_main [--older_than_hours 12]      (no machine time; does not submit anything)"""
import os, sys, json, time, shutil, argparse
from datetime import datetime
ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--older_than_hours", type=float, default=12.0)
a = ap.parse_args()
jf, rf, sf = (os.path.join(a.folder, f) for f in ("jobs.json", "raw.json", "stuck_jobs.json"))
jobs = json.load(open(jf)); raw = json.load(open(rf)); stuck = json.load(open(sf)) if os.path.exists(sf) else {}
now = datetime.now(); moved = {}
for jid, j in list(jobs.items()):
    if all(k in raw for k in j["keys"]): continue
    age_h = (now - datetime.strptime(j["submitted"], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
    if age_h >= a.older_than_hours: moved[jid] = dict(j, moved_out=now.strftime("%Y-%m-%d %H:%M:%S"), age_hours=round(age_h, 1))
if not moved: print("no stuck jobs older than", a.older_than_hours, "h"); sys.exit()
shutil.copy(jf, jf.replace(".json", f"_before_requeue_{now.strftime('%Y%m%d_%H%M')}.json"))
for jid in moved: jobs.pop(jid)
stuck.update(moved); json.dump(stuck, open(sf, "w"), indent=1); json.dump(jobs, open(jf, "w"), indent=1)
n = sum(len(v["keys"]) for v in moved.values())
print(f"moved {len(moved)} stuck jobs ({n} circuits) to {sf}; their circuits will be re-submitted by the next expt_run.py call")
print("stuck job IDs:", ", ".join(moved))
