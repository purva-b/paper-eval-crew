"""The proxy retries 429/5xx with backoff (spec 6.5); Gemini's 503 'high demand' recovers."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PROXY = Path(__file__).resolve().parents[1] / "src/pec/proxy/proxy.py"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_proxy_retries_503_then_succeeds(tmp_path):
    hits = []

    class Flaky(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(1)
            if len(hits) < 3:
                body, code = b'{"error":{"code":503,"status":"UNAVAILABLE"}}', 503
            else:
                body, code = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                         "usage": {"total_tokens": 2}}).encode(), 200
            self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):
            pass

    up = HTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    port = free_port()
    code = f"import runpy,sys; sys.argv=['p']; import http.server as h; h.ThreadingHTTPServer.__init__.__defaults__; " \
           f"m=runpy.run_path(r'{PROXY}', run_name='proxy_mod'); m['ThreadingHTTPServer'](('127.0.0.1',{port}), m['Handler']).serve_forever()"
    env = {**os.environ, "PEC_SECRET": "s", "UPSTREAM": f"http://127.0.0.1:{up.server_port}/v1",
           "PROXY_BACKOFF_BASE": "0.05", "ALLOWED_HOSTS": "127.0.0.1"}
    proc = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close(); break
            except OSError:
                time.sleep(0.1)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "m", "messages": []}).encode(),
                                     headers={"Authorization": "Bearer s", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 200
        assert len(hits) == 3
    finally:
        proc.kill(); up.shutdown()
