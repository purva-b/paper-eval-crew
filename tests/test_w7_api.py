import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from pec import runapi
from pec.api import create_app
from pec.api_fake import fake_start_run
from pec.store import connect

H = {"host": "127.0.0.1"}


@pytest.fixture
def env(tmp_path):
    db_path = str(tmp_path / "pec.sqlite")
    calls = []

    def start(cfg, path):
        calls.append(cfg)
        return fake_start_run(cfg, path, delay=0.01, ask=False)

    app = create_app(db_path, bootstrap_code="code123", token="tok", start_run=start, static_dir=tmp_path / "nostatic",
                     demos_dir=tmp_path / "demos", entries_file=tmp_path / "e.yaml", rules_file=tmp_path / "r.yaml")
    c = TestClient(app, base_url="http://127.0.0.1")
    return c, db_path, calls


def auth(extra=None):
    return {"X-PEC-Token": "tok"} | (extra or {})


def body(**kw):
    return {"paper_url": "https://arxiv.org/abs/2401.00001", "benchmark": False, "models": {}} | kw


def wait_status(c, rid, want, t=5):
    end = time.time() + t
    while time.time() < end:
        s = c.get(f"/v1/runs/{rid}", headers=auth()).json()["status"]
        if s in want:
            return s
        time.sleep(0.02)
    raise AssertionError(s)


def test_token_required_and_error_shape(env):
    c, *_ = env
    r = c.get("/v1/runs")
    assert r.status_code == 401 and set(r.json()["error"]) == {"code", "message"}
    assert c.get("/v1/runs", headers={"X-PEC-Token": "wrong"}).status_code == 401
    assert c.get("/v1/runs", headers=auth()).status_code == 200
    assert c.get("/v1/nope", headers=auth()).json()["error"]["code"] == "not_found"


def test_bootstrap_code_works_once(env):
    c, *_ = env
    assert c.post("/v1/session", json={"code": "bad"}).status_code == 403
    r = c.post("/v1/session", json={"code": "code123"})
    assert r.status_code == 200 and r.json()["token"] == "tok"
    r2 = c.post("/v1/session", json={"code": "code123"})
    assert r2.status_code == 403 and r2.json()["error"]["code"] == "bad_code"


def test_host_check_blocks_dns_rebinding(env):
    c, *_ = env
    assert c.get("/v1/runs", headers=auth({"host": "evil.example.com"})).status_code == 403
    assert c.post("/v1/session", json={"code": "code123"}, headers={"host": "evil.example.com"}).status_code == 403
    assert c.get("/v1/runs", headers=auth({"host": "localhost:8765"})).status_code == 200
    assert c.get("/v1/runs", headers=auth({"host": "127.0.0.1:8765"})).status_code == 200


def test_no_cors(env):
    c, *_ = env
    r = c.options("/v1/runs", headers=auth({"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"}))
    assert "access-control-allow-origin" not in r.headers


def test_create_run_validation(env):
    c, _, calls = env
    for bad in (body(paper_url="nope"), body(models={"builder": "nocolon"}), body(models={"builder": "zzz:model"}),
                body(models={"wizard": "ollama:x"}), body(budget_usd=-1), body(models={"targets": ["ollama:a"]})):
        assert c.post("/v1/runs", json=bad, headers=auth()).status_code == 422, bad
    assert calls == []
    r = c.post("/v1/runs", json=body(models={"builder": "openrouter:meta/llama:free"}), headers=auth())
    assert r.status_code == 201 and r.json()["run_id"].startswith("fake-")
    assert calls[0]["models"]["builder"] == "openrouter:meta/llama:free"


def test_idempotency_key_semantics(env):
    c, _, calls = env
    k = {"Idempotency-Key": "abc"}
    r1 = c.post("/v1/runs", json=body(), headers=auth(k))
    r2 = c.post("/v1/runs", json=body(), headers=auth(k))
    assert r1.status_code == 201 and r2.status_code == 200
    assert r1.json()["run_id"] == r2.json()["run_id"] and len(calls) == 1
    r3 = c.post("/v1/runs", json=body(budget_usd=1.0), headers=auth(k))
    assert r3.status_code == 409 and r3.json()["error"]["code"] == "idempotency_conflict"
    # no key: every request makes a run
    a = c.post("/v1/runs", json=body(), headers=auth()).json()["run_id"]
    b = c.post("/v1/runs", json=body(), headers=auth()).json()["run_id"]
    assert a != b and len(calls) == 3


def test_idempotency_concurrent(env):
    c, _, calls = env
    out = []

    def go():
        out.append(c.post("/v1/runs", json=body(), headers=auth({"Idempotency-Key": "race"})).json()["run_id"])
    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(out)) == 1 and len(calls) == 1


def test_list_paging(env):
    c, *_ = env
    ids = [c.post("/v1/runs", json=body(), headers=auth()).json()["run_id"] for _ in range(5)]
    p1 = c.get("/v1/runs?limit=2", headers=auth()).json()
    assert [r["run_id"] for r in p1["runs"]] == ids[::-1][:2] and p1["next_cursor"]
    p2 = c.get(f"/v1/runs?limit=2&cursor={p1['next_cursor']}", headers=auth()).json()
    p3 = c.get(f"/v1/runs?limit=2&cursor={p2['next_cursor']}", headers=auth()).json()
    assert [r["run_id"] for r in p1["runs"] + p2["runs"] + p3["runs"]] == ids[::-1] and p3["next_cursor"] is None


def sse(c, rid, headers=None):
    r = c.get(f"/v1/runs/{rid}/events", headers=auth(headers))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = []
    for block in r.text.split("\n\n"):
        f = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line and not line.startswith(":"))
        if "id" in f:
            evs.append((int(f["id"]), f["event"], json.loads(f["data"])))
    return evs


def test_sse_and_last_event_id_reconnect(env):
    c, *_ = env
    rid = c.post("/v1/runs", json=body(), headers=auth()).json()["run_id"]
    wait_status(c, rid, {"done"})
    full = sse(c, rid)
    seqs = [e[0] for e in full]
    assert seqs == list(range(1, len(seqs) + 1)) and len(seqs) > 10 and full[-1][1] == "run_status"
    part = sse(c, rid, {"Last-Event-ID": "7"})
    assert [e[0] for e in part] == seqs[7:]
    assert sse(c, rid, {"Last-Event-ID": str(seqs[-1])}) == []
    assert c.get(f"/v1/runs/{rid}/events", headers=auth({"Last-Event-ID": "x"})).status_code == 422
    assert c.get("/v1/runs/nope/events", headers=auth()).status_code == 404


def test_ask_answer_409_and_cancel_resume(tmp_path):
    db_path = str(tmp_path / "pec.sqlite")
    app = create_app(db_path, token="tok", start_run=lambda cfg, p: fake_start_run(cfg, p, delay=0.01, ask=True),
                     static_dir=tmp_path / "x")
    c = TestClient(app, base_url="http://127.0.0.1")
    rid = c.post("/v1/runs", json=body(), headers=auth()).json()["run_id"]
    wait_status(c, rid, {"waiting_for_approval"})
    run = c.get(f"/v1/runs/{rid}", headers=auth()).json()
    aid = run["asks"][0]["ask_id"]
    assert c.post(f"/v1/runs/{rid}/asks/{aid}", json={"decision": "maybe"}, headers=auth()).status_code == 422
    assert c.post(f"/v1/runs/{rid}/asks/nope", json={"decision": "approve"}, headers=auth()).status_code == 404
    assert c.post(f"/v1/runs/other/asks/{aid}", json={"decision": "approve"}, headers=auth()).status_code == 404
    r = c.post(f"/v1/runs/{rid}/asks/{aid}", json={"decision": "approve"}, headers=auth())
    assert r.status_code == 200
    r = c.post(f"/v1/runs/{rid}/asks/{aid}", json={"decision": "deny"}, headers=auth())
    assert r.status_code == 409 and r.json()["error"]["code"] == "already_answered"
    assert connect(db_path).execute("SELECT decision FROM asks WHERE ask_id=?", (aid,)).fetchone()[0] == "approve"
    wait_status(c, rid, {"done"})
    assert c.post(f"/v1/runs/{rid}/cancel", headers=auth()).json()["noop"] is True
    assert c.post(f"/v1/runs/{rid}/resume", headers=auth()).json()["noop"] is True


def test_ask_answer_race_exactly_one_wins(tmp_path):
    db_path = str(tmp_path / "pec.sqlite")
    app = create_app(db_path, token="tok", start_run=lambda cfg, p: "x", static_dir=tmp_path / "x")
    db = connect(db_path)
    db.execute("INSERT INTO runs (run_id, status) VALUES ('r','waiting_for_approval')")
    db.execute("INSERT INTO asks (ask_id, run_id, status) VALUES ('a','r','pending')")
    c = TestClient(app, base_url="http://127.0.0.1")
    codes = []
    ts = [threading.Thread(target=lambda: codes.append(
        c.post("/v1/runs/r/asks/a", json={"decision": "approve"}, headers=auth()).status_code)) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(codes) == [200] + [409] * 5


def test_cancel_running_and_resume_interrupted(tmp_path):
    db_path = str(tmp_path / "pec.sqlite")
    app = create_app(db_path, token="tok", start_run=lambda cfg, p: fake_start_run(cfg, p, delay=0.2, ask=False),
                     static_dir=tmp_path / "x")
    c = TestClient(app, base_url="http://127.0.0.1")
    rid = c.post("/v1/runs", json=body(), headers=auth()).json()["run_id"]
    r = c.post(f"/v1/runs/{rid}/cancel", headers=auth()).json()
    assert r == {"run_id": rid, "status": "cancelled", "noop": False}
    db = connect(db_path)
    db.execute("INSERT INTO runs (run_id, status) VALUES ('i','interrupted')")
    r = c.post("/v1/runs/i/resume", headers=auth()).json()
    assert r["noop"] is False and r["status"] == "queued"
    assert c.post("/v1/runs/i/resume", headers=auth()).json()["noop"] is True


def test_results_package_demo_health_models_rules_coverage(env, tmp_path):
    c, db_path, _ = env
    db = connect(db_path)
    db.execute("INSERT INTO runs (run_id, entry, status) VALUES ('r1','ahb','done')")
    for side, v in (("ours", [1, 0, 1]), ("ours", [1, 1, 1])):
        pass
    for k, vals in ((1, ["1", "0"]), (2, ["1", "1"])):
        for i, v in enumerate(vals):
            db.execute("INSERT INTO scores VALUES ('r1','ours','t','m',?,?,?)", (k, f"s{i}", v))
    res = c.get("/v1/runs/r1/results", headers=auth()).json()["scores"][0]
    assert res["mean"] == pytest.approx(0.75) and res["sem"] == pytest.approx(0.25) and res["runs"] == 2
    assert c.get("/v1/runs/r1/package", headers=auth()).status_code == 404
    pkg = tmp_path / "runs" / "r1"
    pkg.mkdir(parents=True)
    (pkg / "package.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)
    assert c.get("/v1/runs/r1/package", headers=auth()).content.startswith(b"PK")
    (tmp_path / "demos").mkdir()
    (tmp_path / "demos" / "d1.json").write_text('{"events": []}')
    assert c.get("/v1/demo/d1", headers=auth()).json() == {"events": []}
    assert c.get("/v1/demo/..%2Fsecret", headers=auth()).status_code == 404
    assert c.get("/v1/demo/nope", headers=auth()).status_code == 404
    h = c.get("/v1/health", headers=auth()).json()
    assert h["db"]["ok"] is True
    m = c.get("/v1/models", headers=auth()).json()
    assert {r["role"] for r in m["roles"]} == {"reader", "builder", "targets", "grader", "baseline"}
    assert all(b == "free" for r in m["roles"] for b in r["badges"])
    t = c.post("/v1/models/test", json={"model": "bogus:x"}, headers=auth())
    assert t.status_code == 422
    rules = c.get("/v1/rules", headers=auth()).json()["rules"]
    assert [r["id"] for r in rules] == [f"R{i}" for i in range(1, 8)]
    (tmp_path / "e.yaml").write_text("- entry: ahb\n- entry: other\n")
    db.execute("INSERT INTO register_checks (entry, scan_category) VALUES ('ahb','A')")
    runapi.emit(db, "r1", "run_status", {"status": "done", "covered": True})
    cov = c.get("/v1/coverage", headers=auth()).json()
    assert cov["total"] == 2 and cov["covered"] == 1
    assert {x["category"]: x["covered"] for x in cov["categories"]} == {"A": 1, "?": 0}


def test_keys_never_echoed(env):
    c, *_ = env
    r = c.post("/v1/runs", json=body(keys={"groq": "SECRET-KEY"}), headers=auth())
    assert "SECRET-KEY" not in r.text
    rid = r.json()["run_id"]
    assert "SECRET-KEY" not in c.get(f"/v1/runs/{rid}", headers=auth()).text
    assert "SECRET-KEY" not in connect(env[1]).execute("SELECT config_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0]


def test_static_served_without_token(tmp_path):
    sd = tmp_path / "dist"
    sd.mkdir()
    (sd / "index.html").write_text("<html>ui</html>")
    app = create_app(str(tmp_path / "p.sqlite"), token="tok", static_dir=sd)
    c = TestClient(app, base_url="http://127.0.0.1")
    assert c.get("/").text == "<html>ui</html>"
    assert c.get("/", headers={"host": "evil.com"}).status_code == 403
