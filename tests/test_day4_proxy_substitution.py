"""Grader substitution in the proxy (spec 11.7): unit test of resolve_model plus a live loopback test of the
handler with a mock upstream (no Docker)."""

import importlib.util
import json
import socket
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

PROXY = Path(__file__).resolve().parents[1] / "src/pec/proxy/proxy.py"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Upstream(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append(body["model"])
        data = json.dumps({"choices": [{"message": {"content": "ok"}}], "model": body["model"],
                           "usage": {"total_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def proxy(monkeypatch_module):
    up_port = free_port()
    up = ThreadingHTTPServer(("127.0.0.1", up_port), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    for k, v in {"PEC_SECRET": "s1", "SUBSTITUTE_SECRET": "ref1", "UPSTREAM": f"http://127.0.0.1:{up_port}/v1",
                 "ALLOWED_MODELS": "grader-free,target-free", "GRADER_MODEL": "grader-free"}.items():
        monkeypatch_module.setenv(k, v)
    spec = importlib.util.spec_from_file_location("pec_proxy_under_test", PROXY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    port = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield mod, port
    srv.shutdown()
    up.shutdown()


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def call(port, secret, model):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "x"}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, method="POST")
    req.add_header("Authorization", f"Bearer {secret}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def test_resolve_model_pure(proxy):
    mod, _ = proxy
    allowed = {"g", "t"}
    assert mod.resolve_model("openai/gpt-4o", allowed, "g", True) == ("g", True)
    assert mod.resolve_model("t", allowed, "g", True) == ("t", False)          # run models pass through
    assert mod.resolve_model("openai/gpt-4o", allowed, "g", False) == ("openai/gpt-4o", False)
    assert mod.resolve_model("x", allowed, "", True) == ("x", False)           # no grader configured


def test_reference_caller_gets_substituted_and_logged(proxy, capsys):
    _, port = proxy
    Upstream.seen.clear()
    status, body = call(port, "ref1", "openai/gpt-4o")
    assert status == 200 and Upstream.seen == ["grader-free"]
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert {"event": "substitute", "requested": "openai/gpt-4o", "used": "grader-free"} in logs


def test_builder_side_caller_is_not_substituted(proxy):
    _, port = proxy
    Upstream.seen.clear()
    assert call(port, "s1", "openai/gpt-4o")[0] == 403  # R7 still blocks on the normal secret
    assert Upstream.seen == []
    assert call(port, "s1", "target-free")[0] == 200


def test_bad_secret_still_401(proxy):
    _, port = proxy
    assert call(port, "nope", "grader-free")[0] == 401
