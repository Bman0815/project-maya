#!/usr/bin/env python3
"""router_bench.py — measures the router against two mock Maya instances on this laptop.

Arms (one parameter each, control measured, interleaved, 3 rounds):
  R  through the router (least-loaded, cap 1 per instance)
  D  direct, static split (client i pinned to instance i%2) — the "no router" deployment
Load cases:
  equal   6 clients x 4 requests each, ~110 ms/request
  skew    client 0 sends 14 requests, clients 1-5 send 2 each (one long agent turn + short ones)
  fail    instance 1 is marked down before the run starts
Metric: wall time of the batch, throughput, per-request latency p50/p95, router queue wait,
routing split. Median over 3 interleaved rounds; the rank is the result, absolutes are local.
"""
import http.client, json, statistics, subprocess, threading, time

ROUTER = ("127.0.0.1", 8090)
INST = [("127.0.0.1", 8081), ("127.0.0.1", 8082)]
ROUNDS = 3


def one(addr, role, tokens=20):
    t0 = time.monotonic()
    c = http.client.HTTPConnection(addr[0], addr[1], timeout=120)
    body = json.dumps({"model": "m", "max_tokens": tokens, "stream": True,
                       "messages": [{"role": "user", "content": "x"}], "role": role}).encode()
    c.putrequest("POST", "/v1/chat/completions")
    c.putheader("Content-Type", "application/json")
    c.putheader("X-Maya-Role", role)
    c.putheader("Content-Length", str(len(body)))
    c.endheaders()
    c.send(body)
    r = c.getresponse()
    while r.read(8192):
        pass
    return {"lat": time.monotonic() - t0, "status": r.status,
            "routed": r.getheader("X-Maya-Routed-To"),
            "wait_ms": int(r.getheader("X-Maya-Queue-Wait-Ms") or 0)}


def run(arm, counts, mode="none"):
    subprocess.run(["curl", "-s", "http://127.0.0.1:8082/admin/up"], capture_output=True)
    subprocess.run(["curl", "-s", "http://127.0.0.1:8082/admin/slow?factor=1.0"], capture_output=True)
    if mode == "down":
        subprocess.run(["curl", "-s", "http://127.0.0.1:8082/admin/down"], capture_output=True)
    elif mode == "slow2":
        subprocess.run(["curl", "-s", "http://127.0.0.1:8082/admin/slow?factor=2.0"], capture_output=True)
    if mode != "none":
        time.sleep(1.2)                                  # two probe intervals -> state settled
    out, lock = [], threading.Lock()

    def client(i, n):
        addr = ROUTER if arm == "R" else INST[i % 2]
        for k in range(n):
            try:
                res = one(addr, "agent" if k % 2 == 0 else "orchestrator")
            except Exception as e:
                res = {"lat": 0.0, "status": 0, "routed": None, "wait_ms": 0, "err": str(e)}
            with lock:
                out.append(res)

    t0 = time.monotonic()
    th = [threading.Thread(target=client, args=(i, n)) for i, n in enumerate(counts)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.monotonic() - t0
    ok = [o for o in out if o["status"] == 200]
    lat = sorted(o["lat"] for o in ok)

    def p(q):
        return lat[min(len(lat) - 1, int(q * (len(lat) - 1)))] if lat else 0.0

    routed = {}
    for o in ok:
        if o["routed"]:
            routed[o["routed"].rsplit(":", 1)[-1]] = routed.get(o["routed"].rsplit(":", 1)[-1], 0) + 1
    subprocess.run(["curl", "-s", "http://127.0.0.1:8082/admin/up"], capture_output=True)
    subprocess.run(["curl", "-s", "http://127.0.0.1:8082/admin/slow?factor=1.0"], capture_output=True)
    return {"arm": arm, "mode": mode, "requests": len(out), "ok": len(ok),
            "wall_s": wall, "p50_s": p(0.5), "p95_s": p(0.95),
            "wait_ms_p50": (statistics.median([o["wait_ms"] for o in ok]) if ok else 0),
            "wait_ms_max": (max([o["wait_ms"] for o in ok]) if ok else 0), "routed": routed}


def seq_latency(addr, n=5):
    vals = [one(addr, "agent")["lat"] for _ in range(n)]
    return statistics.median(vals)


if __name__ == "__main__":
    print("seq latency direct ms:", round(seq_latency(INST[0]) * 1000, 1),
          "| via router ms:", round(seq_latency(ROUTER) * 1000, 1), flush=True)
    cases = [("equal", [4] * 6, "none"), ("slow2", [4] * 6, "slow2"), ("fail", [4] * 6, "down")]
    rows = []
    for case, counts, mode in cases:
        for r in range(ROUNDS):
            for arm in ("D", "R"):
                rec = run(arm, counts, mode)
                rec["case"] = case
                rec["round"] = r
                rows.append(rec)
    print("\ncase   arm slow2  wall_s  p50_s  p95_s  wait_p50  wait_max  ok      split")
    for case, _, mode in cases:
        for arm in ("D", "R"):
            sel = [x for x in rows if x["case"] == case and x["arm"] == arm]
            med = lambda k: statistics.median(x[k] for x in sel)
            ok = sum(x["ok"] for x in sel), sum(x["requests"] for x in sel)
            split = sel[0]["routed"] if arm == "R" else {}
            print(f"{case:6s} {arm}   {mode:5s} {med('wall_s'):6.3f} "
                  f"{med('p50_s'):6.3f} {med('p95_s'):6.3f} {med('wait_ms_p50'):8.0f} "
                  f"{med('wait_ms_max'):8.0f}  {ok[0]:3d}/{ok[1]:<3d} {split}")
    json.dump(rows, open("bench-rows.json", "w"), indent=1)
    print("\nraw rows -> bench-rows.json")
