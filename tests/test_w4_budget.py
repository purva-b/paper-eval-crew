"""W4: R4 reserve-then-reconcile, caps, 402 flow, free entries cost 0, unknown-price token cap, crash reconcile,
the two-thread reservation race, the internal listener."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from pec.budget import Budget, FreeModels, Prices, r7_allowed
from pec.internal_api import InternalServer
from pec.store import connect

PRICES = Prices({"paidmodel": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
                 "gpt-oss-20b-ish": {"input_cost_per_token": 5e-6, "output_cost_per_token": 5e-6}})
FREE = FreeModels([{"provider": "ollama", "model": "*", "kind": "guaranteed"},
                   {"provider": "openrouter", "model": "*:free", "kind": "guaranteed"},
                   {"provider": "groq", "model": "gpt-oss-20b-ish", "kind": "free_if_no_billing"}])


def make(tmp_path, budget_usd=0.0, cfg=None, run="r1"):
    path = tmp_path / "pec.db"
    db = connect(path)
    db.execute("INSERT OR REPLACE INTO runs (run_id, budget_usd, spent_usd, reserved_usd, config_json) VALUES (?,?,0,0,?)",
               (run, budget_usd, json.dumps(cfg or {})))
    db.close()
    return Budget(path, PRICES, FREE)


def run_row(b, run="r1"):
    db = connect(b.db_path)
    try:
        return db.execute("SELECT spent_usd, reserved_usd, spent_tokens_json FROM runs WHERE run_id=?", (run,)).fetchone()
    finally:
        db.close()


def events(b, typ):
    db = connect(b.db_path)
    try:
        return [json.loads(p) for (p,) in db.execute("SELECT payload_json FROM events WHERE type=?", (typ,))]
    finally:
        db.close()


def test_reserve_then_reconcile_moves_estimate_to_real(tmp_path):
    b = make(tmp_path, budget_usd=1.0)
    r = b.reserve("r1", "builder", "x", "paidmodel", 1000, 500)
    assert r.ok and r.est_usd == pytest.approx(1000 * 1e-6 + 500 * 2e-6)
    assert run_row(b)[1] == pytest.approx(r.est_usd)
    out = b.reconcile(r.reservation_id, 800, 100)
    assert out["real_usd"] == pytest.approx(800e-6 + 200e-6)
    spent, reserved, st = run_row(b)
    assert spent == pytest.approx(1e-3) and reserved == 0
    assert json.loads(st) == {"total": 900, "roles": {"builder": 900}}
    assert b.reconcile(r.reservation_id, 1, 1)["reason"] == "already_closed"   # idempotent


def test_default_budget_zero_refuses_priced_paid_model(tmp_path):
    b = make(tmp_path)   # budget $0
    r = b.reserve("r1", "builder", "x", "paidmodel", 10, 10)
    assert not r.ok and r.status == 402 and r.code == "cap_reached"


def test_usd_cap_402_then_approve_resumes(tmp_path):
    b = make(tmp_path, budget_usd=0.01)
    r1 = b.reserve("r1", "builder", "x", "paidmodel", 1000, 2000)   # 0.005
    assert r1.ok
    r2 = b.reserve("r1", "builder", "x", "paidmodel", 1000, 2500)   # 0.006 -> over
    assert not r2.ok and (r2.status, r2.code) == (402, "cap_reached")
    assert events(b, "budget_ask")[0]["kind"] == "usd"
    b.reconcile(r1.reservation_id, 1000, 2000)
    b.raise_cap("r1", budget_usd=0.05)
    assert b.reserve("r1", "builder", "x", "paidmodel", 1000, 2500).ok


def test_warn_at_80_percent_once(tmp_path):
    b = make(tmp_path, cfg={"token_cap": 1000})
    assert b.reserve("r1", "reader", "ollama", "m", 100, 600).warn == ""
    w = b.reserve("r1", "reader", "ollama", "m", 50, 100)           # 850 / 1000
    assert w.ok and "85%" in w.warn
    b.reserve("r1", "reader", "ollama", "m", 10, 10)
    assert len(events(b, "budget_warn")) == 1                       # logged once per cap value


def test_token_cap_applies_to_free_models_too(tmp_path):
    b = make(tmp_path, cfg={"token_cap": 1000})
    assert b.reserve("r1", "builder", "ollama", "qwen", 100, 800).ok
    r = b.reserve("r1", "builder", "ollama", "qwen", 100, 200)
    assert not r.ok and r.status == 402 and "tokens cap" in r.reason


def test_role_cap(tmp_path):
    b = make(tmp_path, cfg={"token_cap": 100000, "role_token_caps": {"builder": 500}})
    assert b.reserve("r1", "builder", "ollama", "q", 100, 300).ok
    assert not b.reserve("r1", "builder", "ollama", "q", 100, 300).ok
    assert b.reserve("r1", "reader", "ollama", "q", 100, 300).ok     # other role unaffected


def test_free_entries_cost_zero_even_with_paid_litellm_price(tmp_path):
    b = make(tmp_path, budget_usd=0.0, cfg={"token_cap": 10_000})
    # groq:gpt-oss-20b-ish has a paid LiteLLM price AND a free_models.yaml entry
    assert PRICES.lookup("groq", "gpt-oss-20b-ish") == (5e-6, 5e-6)
    r = b.reserve("r1", "targets", "groq", "gpt-oss-20b-ish", 500, 500)
    assert r.ok and r.est_usd == 0.0
    b.reconcile(r.reservation_id, 400, 400)
    assert run_row(b)[0] == 0.0
    assert b.reserve("r1", "x", "openrouter", "meta/llama:free", 10, 10).est_usd == 0.0
    # same ID without :free is paid and unknown -> needs a token cap
    assert b.cost("openrouter", "meta/llama", 10, 10) is None


def test_unknown_price_paid_model_needs_and_obeys_token_cap(tmp_path):
    b = make(tmp_path)   # no token cap configured at all
    r = b.reserve("r1", "builder", "anthropic", "claude-future", 100, 100)
    assert not r.ok and r.status == 402 and r.reason == "unknown_price_needs_token_cap"
    b.raise_cap("r1", role="builder", role_token_cap=1000)
    ok = b.reserve("r1", "builder", "anthropic", "claude-future", 100, 400)
    assert ok.ok and ok.est_usd == 0.0 and ok.priced is False
    b.reconcile(ok.reservation_id, 90, 300)
    assert run_row(b)[0] == 0.0                                     # no dollars invented
    assert not b.reserve("r1", "builder", "anthropic", "claude-future", 100, 600).ok   # 390 + 700 > 1000


def test_missing_max_tokens_uses_default(tmp_path):
    b = make(tmp_path, cfg={"token_cap": 100000})
    r = b.reserve("r1", "x", "ollama", "q", 10, None)
    assert r.est_tokens == 10 + 4096


def test_unknown_run(tmp_path):
    b = make(tmp_path)
    assert b.reserve("nope", "x", "ollama", "q", 1, 1).status == 404


def test_failed_call_releases_reservation(tmp_path):
    b = make(tmp_path, budget_usd=1.0)
    r = b.reserve("r1", "x", "x", "paidmodel", 1000, 1000)
    b.reconcile(r.reservation_id, failed=True)
    spent, reserved, _ = run_row(b)
    assert spent == 0 and reserved == 0


def test_two_threads_each_over_half_remaining_exactly_one_wins(tmp_path):
    """Spec §7.5 test. Repeated so a lost race would show."""
    for i in range(15):
        b = make(tmp_path, budget_usd=0.01, run=f"race{i}")
        # each call needs 0.0006 of 0.001 ... scale: est = 6000*1e-6 + 0 = 0.006 > half of 0.01
        out, gate = [], threading.Barrier(2)

        def go():
            gate.wait()
            out.append(b.reserve(f"race{i}", "x", "x", "paidmodel", 5000, 500).ok)   # 0.006

        ts = [threading.Thread(target=go) for _ in range(2)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert sorted(out) == [False, True], (i, out)
        assert run_row(b, f"race{i}")[1] == pytest.approx(0.006)


def test_many_threads_never_exceed_cap(tmp_path):
    b = make(tmp_path, cfg={"token_cap": 10_000})
    ok, gate = [], threading.Barrier(12)

    def go():
        gate.wait()
        ok.append(b.reserve("r1", "x", "ollama", "q", 100, 900).ok)   # 1000 each, cap fits 10

    ts = [threading.Thread(target=go) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(ok) == 10


def test_crash_reconcile_paid_at_estimate_free_at_zero_dollars(tmp_path):
    b = make(tmp_path, budget_usd=1.0, cfg={"token_cap": 1_000_000})
    paid = b.reserve("r1", "builder", "x", "paidmodel", 1000, 1000)
    free = b.reserve("r1", "reader", "ollama", "q", 500, 500)
    live = b.reserve("r1", "reader", "ollama", "q", 5, 5)
    assert run_row(b)[1] == pytest.approx(paid.est_usd)
    n = b.recover("r1", in_flight={live.reservation_id})             # simulated restart
    assert n == 2
    spent, reserved, st = run_row(b)
    assert spent == pytest.approx(paid.est_usd)                      # over-counted, never under-counted
    assert reserved == 0
    assert json.loads(st)["total"] == 2000 + 1000
    db = connect(b.db_path)
    opened = {r[0] for r in db.execute("SELECT reservation_id FROM reservations WHERE open=1")}
    assert opened == {live.reservation_id}
    assert db.execute("SELECT real_usd FROM reservations WHERE reservation_id=?", (free.reservation_id,)).fetchone()[0] == 0
    db.close()
    assert b.recover("r1") == 1                                      # the live one closes once nothing is in flight


def test_r7_allowed():
    assert r7_allowed("ollama:q", ["ollama:q"], FREE)
    assert not r7_allowed("anthropic:claude-x", ["ollama:q"], FREE)
    assert r7_allowed("groq:gpt-oss-20b-ish", [], FREE)              # exact free default
    assert not r7_allowed("ollama:other", [], FREE)                  # wildcard entries are not defaults


def test_pinned_prices_and_free_yaml_load():
    p = Prices.load()
    assert p.source["entries"] > 7000 and len(p.source["commit"]) == 40
    assert p.lookup("openai", "gpt-4o") == (2.5e-6, 1e-5)
    f = FreeModels.load()
    assert f.kind("ollama", "qwen2.5:0.5b") == "guaranteed"
    assert f.kind("openrouter", "meta/llama:free") == "guaranteed"
    assert f.kind("openrouter", "meta/llama") is None
    assert f.kind("groq", "openai/gpt-oss-20b") == "free_if_no_billing"
    assert f.kind("anthropic", "claude-sonnet-4-5") is None


# ---- internal listener ---------------------------------------------------------------------------
def post(srv, path, obj, token="tok", host=None):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.port}{path}", data=json.dumps(obj).encode(), method="POST")
    req.add_header("X-PEC-Internal-Token", token)
    if host:
        req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_internal_api_reserve_reconcile_log_and_auth(tmp_path):
    b = make(tmp_path, cfg={"token_cap": 1000})
    srv = InternalServer(b.db_path, "tok", allowed_hosts={"127.0.0.1"}, budget=b).start()
    try:
        body = {"run_id": "r1", "role": "b", "provider": "ollama", "model": "q", "input_tokens": 100, "max_tokens": 400}
        s, r = post(srv, "/v1/internal/reserve", body)
        assert s == 200 and r["ok"]
        s, r2 = post(srv, "/v1/internal/reserve", {**body, "max_tokens": 900})
        assert s == 402 and r2["error"]["code"] == "cap_reached"
        assert post(srv, "/v1/internal/reconcile", {"reservation_id": r["reservation_id"], "input_tokens": 90,
                                                   "output_tokens": 10})[1]["closed"]
        assert post(srv, "/v1/internal/log", {"run_id": "r1", "rule_id": "R7", "decision": "block"})[0] == 200
        assert post(srv, "/v1/internal/log", {"run_id": "r1", "rule_id": "R4", "decision": "block"})[0] == 200
        db = connect(b.db_path)
        assert db.execute("SELECT COUNT(*) FROM guard_log WHERE node='proxy'").fetchone()[0] == 2
        db.close()
        assert post(srv, "/v1/internal/reserve", body, token="wrong")[0] == 401
        assert post(srv, "/v1/internal/reserve", body, host="evil.example")[0] == 403
        assert post(srv, "/v1/internal/nope", {})[0] == 404
        assert post(srv, "/v1/internal/reserve", {"run_id": "r1"})[0] == 400
    finally:
        srv.stop()
