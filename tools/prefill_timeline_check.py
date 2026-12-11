#!/usr/bin/env python3
"""A032 check: the timeline against the engine's own stage line.

For every chunk file: max(end) of all nodes must equal the stage line's `wall` (that is the falsification
criterion of the map: a timeline that misses a phase ends short of the wall).  Also prints, per lane engine,
the busy time and the wall, and the longest path with a simple DP over the declared deps (independent of the
A024 tool, so a defect in one of them shows up as a disagreement).

usage: a032_check.py <tldir> [<stage-line.txt>]
"""
import json
import os
import re
import sys

TL = sys.argv[1]
STAGE = sys.argv[2] if len(sys.argv) > 2 else None


def load(path):
    n = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        n[o["id"]] = o
    return n


def longest(n):
    # Kahn + weighted DP on the declared deps only (absolute times are not used as an edge)
    indeg = {k: 0 for k in n}
    succ = {k: [] for k in n}
    for k, o in n.items():
        for d in o.get("deps") or []:
            if d in n:
                indeg[k] += 1
                succ[d].append(k)
    dur = {k: max(0.0, (o["end"] - o["start"]) if (o["end"] is not None and o["start"] is not None) else 0.0)
           for k, o in n.items()}
    best = {}
    reach = {}
    q = [k for k in n if indeg[k] == 0]
    for k in q:
        best[k] = dur[k]
        reach[k] = [k]
    head = 0
    seen = 0
    while head < len(q):
        k = q[head]
        head += 1
        seen += 1
        for s in succ[k]:
            cand = best[k] + dur[s]
            if s not in best or cand > best[s]:
                best[s] = cand
                reach[s] = reach[k] + [s]
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)
    if seen != len(n):
        return None, None, "CYCLE (%d of %d nodes reachable)" % (seen, len(n))
    win = max(best, key=lambda k: best[k])
    return best[win], reach[win], None


def walls(stage):
    w = {}
    for line in open(stage):
        m = re.search(r"CUDA(\d) chunk (\d+)/(\d+), (\d+) tokens, wall (\d+) ms", line)
        if m:
            w["trace-cuda%s-chunk%02d.jsonl" % (m.group(1), int(m.group(2)))] = (int(m.group(5)), int(m.group(4)))
    return w


W = walls(STAGE) if STAGE else {}
print("%-30s %8s %8s %8s %8s %6s %s" % ("file", "wall", "max_end", "dWall%", "path_ms", "nodes", "path head"))
bad = 0
for f in sorted(os.listdir(TL)):
    if not f.endswith(".jsonl"):
        continue
    n = load(os.path.join(TL, f))
    mx = max((o["end"] or 0.0) for o in n.values())
    pt, chain, err = longest(n)
    wall = W.get(f, (None, None))[0]
    d = "" if wall is None else "%7.2f" % (100.0 * (mx - wall) / wall)
    print("%-30s %8s %8.3f %8s %8s %6d %s" % (f, wall if wall is not None else "-", mx, d,
                                              ("%.1f" % pt) if pt is not None else "-", len(n),
                                              err or (chain[0] + " .. " + chain[-1])))
    if wall is not None and abs(mx - wall) > 0.02 * wall:
        bad += 1
print("chunks outside 2%%: %d" % bad)
