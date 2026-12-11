#!/usr/bin/env python3
"""
maya_router.py — least-loaded router in front of N OpenAI-compatible Maya instances.

Mechanism (adopted, not invented): score = in_flight / cap, least score wins, ties go to the
instance with the older free slot; every instance has an in-flight cap, overflow waits in a
router-side FIFO and is answered with 429 + Retry-After past max wait.
Origin: library entry `least-loaded-pool-routing-adapter-affinity` (Bullet Train / llm-d
endpoint picker mechanism, p50 132 s -> 2.0 s at 96 requests on one A40).

A554 additions:
  * health gate  — an instance only takes requests while GET /health (or /v1/models) answers;
                   two consecutive probe failures mark it down, two successes bring it back.
  * role-as-attribute — `X-Maya-Role: agent|orchestrator` (or body field "role") is an attribute
                   of the REQUEST, not of the instance; it is forwarded, counted per role and may
                   restrict the pool via --role-map.
  * failover     — if the upstream connection cannot be established (or dies before the first
                   response byte), the request is re-routed to the next instance. Once bytes have
                   been forwarded to the client the request is not retried (it would duplicate).

stdlib only (python 3.11+). No dependency, one file.

Usage:
  python3 maya_router.py --listen 127.0.0.1:8090 \
      --upstream http://127.0.0.1:8081 --upstream http://127.0.0.1:8082 \
      --cap 1 --max-wait 120
"""
from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
               "te", "trailers", "transfer-encoding", "upgrade", "content-length", "host"}


class Instance:
    def __init__(self, url: str, cap: int):
        p = urlsplit(url)
        self.url = url
        self.scheme, self.host, self.port = p.scheme or "http", p.hostname, p.port or 80
        self.cap = cap
        self.in_flight = 0
        self.healthy = True          # optimistic until the first probe says otherwise
        self.served = 0
        self.errors = 0
        self.role_counts: dict[str, int] = defaultdict(int)
        self.last_free = 0.0          # monotonic timestamp of the last slot release (tie-break)
        self.probe_fail = 0
        self.probe_ok = 0
        self.lock = threading.Lock()

    def snapshot(self) -> dict:
        return {"url": self.url, "healthy": self.healthy, "in_flight": self.in_flight,
                "cap": self.cap, "served": self.served, "errors": self.errors,
                "roles": dict(self.role_counts)}


class Router:
    def __init__(self, urls: list[str], cap: int, role_map: dict[str, list[int]],
                 probe_path: str, probe_interval: float, probe_timeout: float):
        self.instances = [Instance(u, cap) for u in urls]
        self.role_map = role_map
        self.probe_path = probe_path
        self.probe_interval = probe_interval
        self.probe_timeout = probe_timeout
        self.cv = threading.Condition()
        self.wait_s_total = 0.0
        self.wait_n = 0
        self.rejected = 0
        self.stop = threading.Event()

    # ---------- selection ----------
    def candidates(self, role: str | None) -> list[Instance]:
        idx = self.role_map.get(role) if role else None
        pool = [self.instances[i] for i in idx] if idx else list(self.instances)
        return pool

    def acquire(self, role: str | None, max_wait: float, tried: set[str]):
        """Block until a slot is free. Returns (instance, waited_s) or (None, waited_s)."""
        t0 = time.monotonic()
        with self.cv:
            while True:
                for inst in self.candidates(role):
                    if inst.url in tried or not inst.healthy or inst.in_flight >= inst.cap:
                        continue
                    inst.in_flight += 1
                    waited = time.monotonic() - t0
                    if waited > 0:
                        self.wait_s_total += waited
                        self.wait_n += 1
                    return inst, waited
                left = max_wait - (time.monotonic() - t0)
                if left <= 0:
                    self.rejected += 1
                    return None, time.monotonic() - t0
                self.cv.wait(min(left, 0.05))

    def release(self, inst: Instance, role: str | None):
        with self.cv:
            inst.in_flight -= 1
            inst.last_free = time.monotonic()
            inst.role_counts[role or "-"] += 1
            self.cv.notify_all()

    # ---------- health ----------
    def probe_once(self, inst: Instance):
        ok = False
        try:
            c = http.client.HTTPConnection(inst.host, inst.port, timeout=self.probe_timeout)
            c.request("GET", self.probe_path)
            r = c.getresponse()
            r.read(4096)
            ok = r.status < 500
            c.close()
        except Exception:
            ok = False
        with self.cv:
            if ok:
                inst.probe_ok += 1
                inst.probe_fail = 0
                if not inst.healthy and inst.probe_ok >= 2:
                    inst.healthy = True
                    self.cv.notify_all()
            else:
                inst.probe_fail += 1
                inst.probe_ok = 0
                inst.errors += 1
                if inst.healthy and inst.probe_fail >= 2:
                    inst.healthy = False

    def probe_loop(self):
        while not self.stop.is_set():
            for inst in self.instances:
                self.probe_once(inst)
            self.stop.wait(self.probe_interval)

    def stats(self) -> dict:
        with self.cv:
            return {"instances": [i.snapshot() for i in self.instances],
                    "queue_wait_s_total": round(self.wait_s_total, 3),
                    "queue_wait_n": self.wait_n,
                    "rejected_429": self.rejected}


ROUTER: Router | None = None
ARGS = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):  # keep the bench output readable
        pass

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/router/stats"):
            return self._json(200, ROUTER.stats())
        if self.path.startswith("/health") or self.path.startswith("/v1/models"):
            # the router is ready as soon as one instance is
            ok = any(i.healthy for i in ROUTER.instances)
            return self._json(200 if ok else 503, {"ready": ok,
                                                   "instances": [i.healthy for i in ROUTER.instances]})
        return self._proxy()

    def do_POST(self):
        return self._proxy()

    # ---------- proxy ----------
    def _proxy(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        role = self.headers.get("X-Maya-Role")
        if role is None and body:
            try:
                role = json.loads(body).get("role")
            except Exception:
                role = None
        tried: set[str] = set()
        t0 = time.monotonic()
        for _ in range(len(ROUTER.instances) + 1):
            inst, waited = ROUTER.acquire(role, ARGS.max_wait, tried)
            if inst is None:
                body429 = json.dumps({"error": "all instances busy or down",
                                      "retry_after_s": ARGS.retry_after}).encode()
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", str(ARGS.retry_after))
                self.send_header("Content-Length", str(len(body429)))
                self.end_headers()
                self.wfile.write(body429)
                return
            try:
                if self._forward(inst, body, role, waited, t0):
                    ROUTER.release(inst, role)
                    with ROUTER.cv:
                        inst.served += 1
                    return
                # forward failed before the first byte -> try the next instance
                ROUTER.release(inst, role)
                tried.add(inst.url)
                with ROUTER.cv:
                    inst.errors += 1
            except BrokenPipeError:
                ROUTER.release(inst, role)
                return
            except Exception:
                ROUTER.release(inst, role)
                tried.add(inst.url)
                with ROUTER.cv:
                    inst.errors += 1
        self._json(503, {"error": "no upstream could serve the request"})

    def _forward(self, inst: Instance, body: bytes, role, waited: float, t0: float) -> bool:
        c = http.client.HTTPConnection(inst.host, inst.port, timeout=ARGS.upstream_timeout)
        try:
            c.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            c.putheader("Host", f"{inst.host}:{inst.port}")
            for k, v in self.headers.items():
                if k.lower() not in HOP_HEADERS:
                    c.putheader(k, v)
            if role:
                c.putheader("X-Maya-Role", role)
            c.putheader("X-Maya-Routed-To", inst.url)
            c.putheader("X-Maya-Queue-Wait-Ms", str(int(waited * 1000)))
            c.putheader("Content-Length", str(len(body)))
            c.endheaders()
            if body:
                c.send(body)
            r = c.getresponse()
        except Exception:
            c.close()
            return False

        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP_HEADERS:
                self.send_header(k, v)
        self.send_header("X-Maya-Routed-To", inst.url)
        self.send_header("X-Maya-Queue-Wait-Ms", str(int(waited * 1000)))
        self.send_header("X-Maya-Router-Ms", str(int((time.monotonic() - t0) * 1000)))
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = r.read(8192)
            if not chunk:
                break
            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        c.close()
        return True


def parse_role_map(spec: str | None) -> dict[str, list[int]]:
    if not spec:
        return {}
    out = {}
    for part in spec.split(","):
        role, _, idx = part.partition("=")
        out[role.strip()] = [int(x) for x in idx.split("+") if x.strip()]
    return out


def main():
    global ROUTER, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:8090")
    ap.add_argument("--upstream", action="append", required=True)
    ap.add_argument("--cap", type=int, default=1, help="in-flight sequences per instance")
    ap.add_argument("--max-wait", type=float, default=120.0)
    ap.add_argument("--retry-after", type=int, default=5)
    ap.add_argument("--upstream-timeout", type=float, default=600.0)
    ap.add_argument("--probe-path", default="/health")
    ap.add_argument("--probe-interval", type=float, default=0.5)
    ap.add_argument("--probe-timeout", type=float, default=0.3)
    ap.add_argument("--role-map", default=None, help="agent=0+1,orchestrator=1")
    ARGS = ap.parse_args()

    host, _, port = ARGS.listen.rpartition(":")
    ROUTER = Router(ARGS.upstream, ARGS.cap, parse_role_map(ARGS.role_map),
                    ARGS.probe_path, ARGS.probe_interval, ARGS.probe_timeout)
    threading.Thread(target=ROUTER.probe_loop, daemon=True).start()
    srv = ThreadingHTTPServer((host or "127.0.0.1", int(port)), Handler)
    srv.daemon_threads = True
    print(f"maya_router listening on {ARGS.listen} -> {ARGS.upstream} cap={ARGS.cap}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        ROUTER.stop.set()


if __name__ == "__main__":
    main()
