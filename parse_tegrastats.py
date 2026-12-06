#!/usr/bin/env python3
"""
parse_tegrastats.py -- Join a tegrastats log with the JSON event lines printed by measure_jetson_energy.py and
compute energy per inference call (J) for each tier: (P_window - P_idle) * duration / N.
Usage: python parse_tegrastats.py tegrastats.log measure.jsonl > energy.json
"""
import sys, re, json, numpy as np, datetime as dt

log, events = sys.argv[1], sys.argv[2]
P = []  # (unix_time, VDD_IN mW)
for line in open(log):
    m = re.search(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2}).*?VDD_IN (\d+)mW", line)
    if m:
        t = dt.datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp(); P.append((t, int(m.group(2))))
P = np.array(P)
ev = [json.loads(l) for l in open(events) if l.strip().startswith("{")]
idle = [e for e in ev if e.get("event") == "idle_start"]
idle_end = [e for e in ev if e.get("event") == "idle_end"]
def mean_power(t0, t1):
    s = (P[:, 0] >= t0) & (P[:, 0] <= t1); return float(P[s, 1].mean()) if s.any() else float("nan")
p_idle = np.nanmean([mean_power(a["t"], b["t"]) for a, b in zip(idle, idle_end)])
out = dict(idle_mW=p_idle)
for e in ev:
    if "tier" in e:
        p = mean_power(e["t_start"], e["t_end"]); dur = e["t_end"] - e["t_start"]
        out[e["tier"]] = dict(mean_mW=p, incremental_J_per_call=(p - p_idle) / 1000 * dur / e["n"], p50_ms=e["p50_ms"], p95_ms=e["p95_ms"])
print(json.dumps(out, indent=2))
