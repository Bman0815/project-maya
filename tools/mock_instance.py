#!/usr/bin/env python3
"""mock_instance.py — one OpenAI-compatible Maya stand-in with a single decode slot.

Deliberately serial: one request at a time (cap 1), latency = prefill_ms + n_tokens * decode_ms.
Streams SSE like the real engine. /health answers 200 while alive, /admin/down makes it look dead
(health 503 + connections refused for new requests, like a stopped serve).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None
SLOT = threading.Semaphore(1)
DOWN = threading.Event()
SLOW = [1.0]          # /admin/slow?factor=2.0 — contested GPU / cold cache stand-in
SERVED = [0]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _j(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            if DOWN.is_set():
                return self._j(503, {"alive": False})
            return self._j(200, {"alive": True, "slot_free": SLOT._value > 0})
        if self.path.startswith("/admin/down"):
            DOWN.set()
            return self._j(200, {"down": True})
        if self.path.startswith("/admin/up"):
            DOWN.clear()
            return self._j(200, {"down": False})
        if self.path.startswith("/admin/slow"):
            from urllib.parse import parse_qs
            q = parse_qs(self.path.partition("?")[2])
            SLOW[0] = float(q.get("factor", ["1.0"])[0])
            return self._j(200, {"slow": SLOW[0]})
        if self.path.startswith("/stats"):
            return self._j(200, {"served": SERVED[0], "down": DOWN.is_set()})
        return self._j(404, {"error": "no"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if DOWN.is_set():
            return self._j(503, {"error": "instance down"})
        tokens = int(body.get("max_tokens") or 20)
        with SLOT:                                   # one decode slot, like cap 1
            time.sleep(ARGS.prefill_ms * SLOW[0] / 1000.0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(tokens):
                time.sleep(ARGS.decode_ms * SLOW[0] / 1000.0)
                ev = f"data: {json.dumps({'choices':[{'delta':{'content':'x'}}]})}\n\n".encode()
                self.wfile.write(f"{len(ev):X}\r\n".encode() + ev + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        SERVED[0] += 1


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--prefill-ms", type=float, default=30.0)
    ap.add_argument("--decode-ms", type=float, default=3.0)
    ARGS = ap.parse_args()
    s = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    s.daemon_threads = True
    print(f"mock on {ARGS.port} prefill={ARGS.prefill_ms}ms decode={ARGS.decode_ms}ms/token", flush=True)
    s.serve_forever()


if __name__ == "__main__":
    main()
