#!/usr/bin/env python3
"""A032 budget: where a prefill chunk's wall goes, from the timeline (no sums of overlapping counters).

1 per compute-phase name: summed duration (the compute lane's own budget)
2 per layer: the lanes' tails - when the last copy landed vs when the layer's compute mark ended, i.e. who
  waited for whom, and the mixer window (lane idle) beside it
3 the three counters of the stage line for comparison (they are printed by the engine, not recomputed here)

usage: a032_budget.py <timeline.jsonl>
"""
import json
import re
import sys
from collections import defaultdict

P = sys.argv[1]
N = {}
for line in open(P):
    o = json.loads(line)
    N[o["id"]] = o

wall = max(o["end"] for o in N.values() if o["end"] is not None)
print("file %s  nodes %d  wall %.1f ms" % (P, len(N), wall))

# ---- 1 compute phases by name
by = defaultdict(float)
cnt = defaultdict(int)
for k, o in N.items():
    if o["engine"] == "compute" and o["start"] is not None:
        by[o["name"]] += o["end"] - o["start"]
        cnt[o["name"]] += 1
tot = sum(by.values())
print("\ncompute lane, by phase name (sum %.1f ms of a %.1f ms wall):" % (tot, wall))
for n, v in sorted(by.items(), key=lambda kv: -kv[1]):
    if v >= 5.0:
        print("  %-14s %8.1f ms %5.1f %%  %3d x  (%6.1f ms each)" % (n, v, 100.0 * v / wall, cnt[n], v / cnt[n]))

# ---- 2 per layer: lane tails
lay = defaultdict(lambda: {"ring": 0.0, "copy": 0.0, "gap": 0.0, "mixer": 0.0,
                           "last_copy_end": None, "first_ring": None, "mark_end": None, "mark_name": None})
for k, o in N.items():
    if o["engine"] != "copy":
        continue
    m = re.match(r"L(\d+)\.(ring|copy|gap|mixer)\.?(\d+)?", k)
    if not m:
        continue
    il = int(m.group(1))
    kind = m.group(2)
    g = lay[il]
    d = o["end"] - o["start"] if o["start"] is not None else 0.0
    if kind == "mixer":
        g["mixer"] += d
        g["first_ring"] = o["end"]
    else:
        g[kind] += d
        if g["first_ring"] is None:
            g["first_ring"] = o["start"]
        if kind == "copy":
            g["last_copy_end"] = o["end"] if g["last_copy_end"] is None else max(g["last_copy_end"], o["end"])

# the compute mark after each layer's group loop carries the same layer index in its dep chain; find it via the
# merge edge: a compute node whose deps contain an Lxx.* id belongs to layer xx
for k, o in N.items():
    if o["engine"] != "compute":
        continue
    for d in o.get("deps") or []:
        m = re.match(r"L(\d+)\.", d)
        if m:
            il = int(m.group(1))
            lay[il]["mark_end"] = o["end"]
            lay[il]["mark_name"] = o["name"]

print("\nper layer (ms): who waited for whom  [tail = the layer's compute end - the last copy's end;"
      " negative = the copies were the tail, positive = compute ran on after them]")
print("%4s %8s %8s %8s %8s %9s %9s %8s" %
      ("L", "mixer", "ring", "copies", "gaps", "last_copy", "compute_end", "tail"))
row = []
for il in sorted(lay):
    g = lay[il]
    if g["mark_end"] is None or g["last_copy_end"] is None:
        continue
    tail = g["mark_end"] - g["last_copy_end"]
    row.append((il, g, tail))
    print("%4d %8.1f %8.1f %8.1f %8.1f %9.1f %9.1f %8.1f" %
          (il, g["mixer"], g["ring"], g["copy"], g["gap"], g["last_copy_end"], g["mark_end"], tail))

if row:
    sm = sum(g["mixer"] for _, g, _ in row)
    sr = sum(g["ring"] for _, g, _ in row)
    sc = sum(g["copy"] for _, g, _ in row)
    st = sum(t for _, _, t in row)
    pos = [(il, t) for il, _, t in row if t > 0]
    print("\nsums over %d layers: mixer %.1f  ring %.1f  copies %.1f  |  tail(sum) %+.1f  "
          "(compute-after-copies %d layers, %.1f ms; copies last %d layers, %.1f ms)" %
          (len(row), sm, sr, sc, st, len(pos), sum(t for _, t in pos), len(row) - len(pos),
           sum(t for _, _, t in row if t <= 0)))
