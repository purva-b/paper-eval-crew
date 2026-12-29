"""W4: the proxy's R4 path end to end on loopback: proxy -> internal listener -> SQLite, mock upstream."""

import importlib.util
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pec.budget import Budget, FreeModels, Prices
from pec.internal_api import InternalServer
from pec.store import connect

PROXY = Path(__file__).resolve().parents[1] / "src/pec/proxy/proxy.py"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Upstream(BaseHTTPRequestHandler):
    seen: list = []
    fail = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append(body)
        if Upstream.fail:
            data, code = b'{"error":"boom"}', 500
        else:
            data, code = json.dumps({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10}}).encode(), 200
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def rig(tmp_path, monkeypatch):
    Upstream.seen, Upstream.fail = [], False
    db = connect(tmp_path / "pec.db")
    db.execute("INSERT INTO runs (run_id, budget_usd, spent_usd, reserved_usd, config_json) VALUES ('r1',0,0,0,?)",
               (json.dumps({"token_cap": 1000}),))
    db.close()
    prices = Prices({"paid-m": {"input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}})
    free = FreeModels([{"provider": "ollama", "model": "*", "kind": "guaranteed"}])
    budget = Budget(tmp_path / "pec.db", prices, free)
    internal = InternalServer(str(tmp_path / "pec.db"), "itok", allowed_hosts={"127.0.0.1"}, budget=budget).start()
    up_port = free_port()
    up = ThreadingHTTPServer(("127.0.0.1", up_port), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()

    def start_proxy(provider="ollama", models="free-m,paid-m", internal_port=None):
        for k, v in {"PROXY_BACKOFF_BASE": "0.01", "PEC_SECRET": "s1", "UPSTREAM": f"http://127.0.0.1:{up_port}/v1", "ALLOWED_MODELS": models,
                     "INTERNAL_URL": f"http://127.0.0.1:{internal_port or internal.port}", "INTERNAL_TOKEN": "itok",
                     "RUN_ID": "r1", "PROVIDER": provider}.items():
            monkeypatch.setenv(k, v)
        spec = importlib.util.spec_from_file_location(f"pec_proxy_w4_{free_port()}", PROXY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        port = free_port()
        srv = ThreadingHTTPServer(("127.0.0.1", port), mod.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return port, srv

    yield start_proxy, budget, internal, tmp_path
    internal.stop()
    up.shutdown()


def call(port, model="free-m", max_tokens=100, role="builder", content="hello world"):
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    if max_tokens:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    req.add_header("Authorization", "Bearer s1")
    req.add_header("X-PEC-Role", role)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_forward_reconciles_real_usage(rig):
    start, budget, *_ = rig
    port, srv = start()
    s, _ = call(port)
    assert s == 200
    t = budget.totals("r1")
    assert t["spent_tokens"] == {"total": 30, "roles": {"builder": 30}} and t["reserved_tokens"] == 0
    srv.shutdown()


def test_402_cap_reached_at_once_and_upstream_not_called(rig):
    start, budget, *_ = rig
    port, srv = start()
    assert call(port, max_tokens=900)[0] == 200                 # reserves ~910, settles to 30
    assert call(port, max_tokens=900)[0] == 200
    n = len(Upstream.seen)
    s, body = call(port, max_tokens=5000)                       # 5000 > cap 1000
    assert s == 402 and body == {"error": {"code": "cap_reached"}}
    assert len(Upstream.seen) == n                              # never forwarded
    db = connect(budget.db_path)
    assert db.execute("SELECT rule_id, decision FROM guard_log WHERE node='proxy'").fetchall() == [("R4", "block")]
    assert db.execute("SELECT COUNT(*) FROM events WHERE type='budget_ask'").fetchone()[0] == 1
    db.close()
    budget.raise_cap("r1", token_cap=100000)                     # user approves
    assert call(port, max_tokens=5000)[0] == 200
    srv.shutdown()


def test_missing_max_tokens_is_injected(rig):
    start, *_ = rig
    port, srv = start()
    assert call(port, max_tokens=0)[0] == 402                    # default 4096 > cap 1000
    assert Upstream.seen == []
    srv.shutdown()


def test_paid_priced_model_with_zero_budget_blocked(rig):
    start, *_ = rig
    port, srv = start(provider="x")
    assert call(port, model="paid-m")[0] == 402
    assert Upstream.seen == []
    srv.shutdown()


def test_upstream_failure_releases_reservation(rig):
    start, budget, *_ = rig
    port, srv = start()
    Upstream.fail = True
    assert call(port)[0] == 500
    t = budget.totals("r1")
    assert t["reserved_tokens"] == 0 and t["spent_tokens"]["total"] == 0
    srv.shutdown()


def test_internal_unreachable_refuses_the_call(rig):
    start, *_ = rig
    port, srv = start(internal_port=free_port())                # nothing listens there
    s, body = call(port)
    assert s == 503 and body["error"]["code"] == "internal_unreachable"
    assert Upstream.seen == []
    srv.shutdown()


def test_r7_denial_is_logged(rig):
    start, budget, *_ = rig
    port, srv = start()
    assert call(port, model="anthropic-claude")[0] == 403
    db = connect(budget.db_path)
    assert ("R7", "block") in db.execute("SELECT rule_id, decision FROM guard_log WHERE node='proxy'").fetchall()
    db.close()
    srv.shutdown()
